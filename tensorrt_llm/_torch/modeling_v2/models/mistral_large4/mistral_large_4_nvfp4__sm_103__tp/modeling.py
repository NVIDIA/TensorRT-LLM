# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: mistral-large-4-nvfp4 / sm_103 / tp, native text and image inference.

72 layers, hidden 6144, 64 query heads (16 per rank at tp4, 8 at tp8). Attention is MLA without
a q-LoRA (`wq` straight to 64 x 128), a 512-wide latent plus a 64-wide rope key, and DeepSeek
Sparse Attention: an indexer on the 44 `index_sharing == 'full'` layers selects 2048 positions
per query row and each 'shared' layer reuses the selection of the most recent full layer. Every
fourth layer (`i % 4 == 3`) takes no rope, for MLA and for its indexer; the NoPE layers 39,
43, ..., 71 own no latent and attend over layer 35's. Queries are scaled by SSMax,
`s * log(pos + 1) + b` per head, on MLA and on the indexer. Layer 0 is a dense SwiGLU MLP,
layers 1-71 MoE (128 experts, softmax top-4 renormalised, one shared expert). The final logits
are soft-capped at `softmax_tanh_gating`.

The checkpoint is ModelOpt `MIXED_PRECISION`. The routed experts are NVFP4 W4A4: e2m1 weights
with one e4m3 scale per 16 inputs and a global scale per expert, and activations quantized to
NVFP4 under one static global scale per layer and projection. `wq`, `wo`, the indexer's `wq_b`
and the dense and shared MLPs are FP8 e4m3 with 128x128 power-of-two block scales and dynamic
1x128 activation scales. The rest is bf16. The latent KV pool is fp8_ds_mla (656 B per token
and owner layer: 512 e4m3 codes with one power-of-two fp32 scale per 128, and the 64-wide rope
key in bf16), owned by `MistralLarge4CacheManager`; the indexer key pool is fp8 with one scale
per key.

`tp` shards the attention heads, the dense and shared MLPs and `lm_head` over every rank --
four ways on one node of four, or eight ways over two nodes of four (tp8), every width read off
the mapping -- and the routed experts by width: every rank holds all 128 experts, each cut to
its `moe_intermediate_size / moe_tp_size`-wide slice of the intermediate (1536 at tp4, 768 at
tp8), so one runner call over every token returns this rank's partial sum over its slice. The
latent projection, the indexer and the router are replicated. Every layer closes twice on the
all-reduce over every rank fused with the residual add and the next RMSNorm; the second one
sums the ranks' routed and shared partials together. Under chunked prefill, a step of
`q_split_threshold` context rows or more has the indexer's context queries split over every
rank by the engine: each rank selects for its share, and every selecting layer all-gathers the
shares before any layer attends.

The absorbed form throughout: `fused_q = [q_nope @ W_UK | rope(q_pe)]` (576 wide) against the
pooled `[c_kv | k_pe]` latent rows, then `@ W_UV`. Context rows attend over the selection (the
engine's causal index on a step it skipped the indexer) with FlashMLA's bf16 sparse prefill
over the requests' latent rows dequantized out of the pool, so they read the FP8-rounded latent
as the reference does; generation rows run sparse fp8 decode over the pool itself, at this
rank's 16 (tp4) or 8 (tp8) heads at every max_seq_len: cute_dsl_ds_mla_sparse_decode,
FlashMLA's sparse decode arithmetic without the head padding. The prefill kernel, and the
sparse decode a context row past the held workspace runs (FlashMLA's), take 64 heads: this
rank's go first in a 64-head query whose other heads are zero; heads do not interact, so the
zero heads change nothing the live ones compute.

No path is selected by the serving configuration: each step chooses from its own sizes, and
every buffer is sized from the engine's quantities (the attention metadata's max_num_tokens,
max_num_requests, max_seq_len and runtime_features). The context rows take one of two paths,
chosen per step by the step's context KV (every context request's cached and new rows): while
it fits the held workspace, the sparse prefill over those rows dequantized into it; past it,
each context row as a one-row sequence of the sparse fp8 decode over the pool itself, as
generation rows always run. The held workspace, allocated on the first context step, has room
for the most context KV one step can attend, twice over, up to 2**19 rows
(`_ctx_workspace_rows`): a step whose context KV fits twice keeps layer 35's rows beside its
own for the NoPE layers attending over that latent, a longer one gathers them again for each
of those layers. An indexer chunk the engine packs past `max_seq_len` keys is scored request
by request, and the indexer's logits are tiled under a budget from the engine's max_num_tokens
and max_seq_len (`_prefill_logits_budget`), each tile scored with a split-KV schedule built once
per step (every SM busy whatever the tile's row count) and selected with the self-sampling GVR
top-k (`_select_ctx`)."""

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional, Tuple, cast

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.distributed import allgather as tp_allgather
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import step_contract_enabled
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (
    flashinfer_silu_and_mul,
)
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
    fp4_block_scale_moe_runner,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark.vp_markov import (
    SoftcapVocabParallelHead,
    rnn_markov_chain_tokens,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark.worker import (
    MistralLarge4DSparkWorker,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.activation.silu_and_mul_fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    silu_and_mul_fp8_quantize_1x128_packed_ue8m0,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.activation.tanh_softcap import (
    tanh_softcap,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_ds_mla_sparse_decode import (  # noqa: E501
    build as build_ds_mla_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_ds_mla_sparse_decode import (  # noqa: E501
    cute_dsl_ds_mla_sparse_decode,
    cute_dsl_ds_mla_sparse_decode_vup,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_fp8_paged_mqa_logits import (  # noqa: E501
    cute_dsl_fp8_paged_mqa_logits,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_gvr_topk_prefill import (  # noqa: E501
    cute_dsl_gvr_topk_prefill,
    gvr_warmup,
    gvr_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_indexer_k_cache_update import (  # noqa: E501
    build as build_ix_k_cache,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_indexer_k_cache_update import (  # noqa: E501
    cute_dsl_indexer_k_cache_update,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ds_mla_rope_append import (
    ds_mla_rope_append,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.dsa_indexer_topk_decode import (  # noqa: E501
    build_decode_topk_selector,
    dsa_indexer_topk_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fast_attention_helpers import (  # noqa: E501
    effective_gen_col_width,
    optimal_gvr_prefill_tile,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_ctx import (
    flash_mla_sparse_ctx,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fp8_mqa_logits import (
    fp8_mqa_logits,
    mqa_logits_schedule,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fused_kv_norm_rope_append import (  # noqa: E501
    MIN_DECODE_TOKENS as _FUSED_KV_NORM_ROPE_MIN_TOKENS,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fused_kv_norm_rope_append import (  # noqa: E501
    fused_kv_norm_rope_append,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.indexer_k_cache_gather_op import (  # noqa: E501
    indexer_k_cache_gather_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_indexer_q_side_fused import (  # noqa: E501
    ssmax_indexer_q_side_fused,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_q_absorb_rope import (  # noqa: E501
    MAX_TOKENS as _ML4_Q_ABSORB_MAX_TOKENS,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_q_absorb_rope import (  # noqa: E501
    SUPPORTED_HEADS as _ML4_Q_ABSORB_HEADS,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_q_absorb_rope import (  # noqa: E501
    ssmax_q_absorb_rope,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_scaling_fused_q import (
    ssmax_scaling_fused_q,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.sparse_layout import (
    resolved_disagg_role,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.cute_dsl_allreduce_add_rmsnorm import (  # noqa: E501
    allreduce_add2_rmsnorm,
    allreduce_add_rmsnorm_nvfp4,
    cute_dsl_allreduce_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.cute_dsl_allreduce_add_rmsnorm import (  # noqa: E501
    build_workspace as build_lamport_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.sharp_dual_allreduce_add_rmsnorm import (  # noqa: E501
    SharpARWorkspace,
    build_sharp_ar_workspace,
    sharp_dual_allreduce_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.symm_logits_gather import (
    build_workspace as build_logits_gather,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.symm_logits_gather import (
    symm_logits_gather_softcap,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dsa.cute_hist_topk import (
    DG_SCHEDULE_BLOCK_KV,
    ISS_MAX_BATCH_SIZE,
    SHARD_ALIGN,
    build_hist_topk_workspace,
    cute_hist_shard_meta,
    cute_hist_topk,
    hist_topk_logits_width,
    hist_topk_supported,
    iss_l_thresh,
    max_shard_for_world,
    paged_mqa_logits_metadata,
    shard_capacity,
    should_use_iss,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark.draft_ops import (
    triton_draft_attention,
    triton_embed_draft_block,
    triton_latent_tail,
    triton_markov_gate,
    triton_query_rope_tail,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (
    fp8_prequantized_swap_ab_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.low_m_cublas_mm import (
    low_m_cublas_mm as cublas_mm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.fused_fp8_shared_expert_low_m import (  # noqa: E501
    MAX_ROWS as _FUSED_FP8_SHARED_MAX_ROWS,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.fused_fp8_shared_expert_low_m import (  # noqa: E501
    MIN_ROWS as _FUSED_FP8_SHARED_MIN_ROWS,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.fused_fp8_shared_expert_low_m import (  # noqa: E501
    fused_fp8_shared_expert_low_m,
    precompile_fused_fp8_shared_expert_low_m,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.ml4_persistent_moe import (
    MAX_ROWS as _PERSISTENT_TP4_MAX_ROWS,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.ml4_persistent_moe import (
    MIN_ROWS as _PERSISTENT_TP4_MIN_ROWS,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.ml4_persistent_moe import (
    ML4PersistentDecodeWorkspace,
    build_persistent_tp4_workspace,
    persistent_tp4_moe_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.renorm_moe_routing_op import (
    renorm_moe_routing_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.norm.layer_norm import layer_norm
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_dg_prologues import (  # noqa: E501
    layer_norm_fp8_quantize_dg,
    v_up_fp8_quantize_dg,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor.guided_decoder import CapturableGuidedDecoder
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.flash_mla import get_mla_metadata
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

from ..common import (
    _CTX_DECODE_ROWS,
    _CTX_WORKSPACE_ROWS,
    _FLASH_MLA_HEAD_TILE,
    _FLASH_MLA_HEADS,
    _LATENT_LAYOUT,
    _MOE_ACT_SWIGLU,
    _MOE_ROUTING_METHOD,
    _NVFP4_SF_LINEAR,
    _NVFP4_SF_VEC,
    _ctx_host_offsets,
    _ctx_kv_offsets,
    _indexer_blocks,
    _moe_scalars,
    _most_ctx_kv,
    _prefill_logits_budget,
    _rope_tables,
    _step_common,
)
from ..deployment import check_deployment as _check_deployment
from ..draft import DraftModel as _BaseDraftModel
from ..ops.gemm.ml4_bf16_fused_gemv import BF16_FUSED_MAX_TOKENS as _ML4_BF16_FUSED_MAX_TOKENS
from ..ops.gemm.ml4_bf16_fused_gemv import (
    ml4_ix_wk_wp_cache_update,
    ml4_wkv_a_rmsnorm_rope_append,
    precompile_ix_wk_wp,
    precompile_wkv_a_append,
)
from ..ops.gemm.ml4_ix_q_fused import DEFAULT_MAX_TOKENS as _ML4_IXQ_DEFAULT_MAX_TOKENS
from ..ops.gemm.ml4_ix_q_fused import TRITON_LN_MIN_TOKENS as _ML4_IXQ_TRITON_MIN_TOKENS
from ..ops.gemm.ml4_ix_q_fused import ml4_ix_q_fused
from ..ops.gemm.ml4_ix_q_fused import precompile as precompile_ml4_ix_q_fused
from ..ops.gemm.ml4_ix_q_fused import serves as _ml4_ix_q_fused_serves
from ..ops.gemm.ml4_mx_gemv import MAX_TOKENS as _ML4_GEMV_MAX_TOKENS
from ..ops.gemm.ml4_mx_gemv import MMA_WIDTHS as _ML4_GEMV_MMA_WIDTHS
from ..ops.gemm.ml4_mx_gemv import Q_ABSORB_MAX_TOKENS as _ML4_Q_ABSORB_GEMV_MAX_TOKENS
from ..ops.gemm.ml4_mx_gemv import (
    ar_push_tuple_from_lamport,
    ml4_mx_gemv,
    ml4_mx_gemv_q_absorb,
    ml4_mx_gemv_swiglu,
    precompile_q_absorb,
    prepare_r128c4_weight_scale,
    serves_q_absorb,
)
from ..ops.gemm.ml4_mx_gemv import precompile as precompile_ml4_gemv
from ..runtime_hooks import build_ml4_copy_plan, build_tp_runtime_hooks
from ..vision import VisionTower, _image_rows, _splice_image_rows
from ..weights_tp import prepare_decode_v_b
from . import weights as _weights
from .ops.moe.ml4_moe_kernel import HIDDEN as _ML4_MOE_HIDDEN
from .ops.moe.ml4_moe_kernel import SUPPORTED_INTER as _ML4_MOE_SUPPORTED_INTER
from .ops.moe.ml4_moe_kernel import (
    Ml4MoeHandle,
    Ml4MoeState,
    ar_push_desc_from_lamport,
    ml4_moe_engine,
)

# fp8_mqa_logits allocates a `[q_rows, kv_rows]` fp32 score matrix per call; the context
# queries are tiled to keep it under the engine's budget (`_prefill_logits_budget`). Context
# steps are not captured.
# capacity: fixed: the budget's ceiling, one 1 GiB fp32 tile (256 rows at 1048576 keys).
# Mainline's default reachable tile (2**31 logits) would take 8 GiB from the KV pool.
_PREFILL_LOGITS_CEILING = 1 << 28
# DSpark verification (next_n=4) rows and columns served by cluster_radix_topk_decode.
_TOPK_VERIFY_COLUMNS = (20480, 1048584)
_TOPK_VERIFY_ROWS = tuple(range(4, 81, 4))
# Symmetric logits gather capacity for TP4/TP8 fallback (80 rows x 2 slots).
_LOGITS_GATHER_ROWS = 80
_TARGET_LOGITS_SLOT = 0
_DRAFT_LOGITS_SLOT = 1
# Minimum prefill row count for fused Triton V-up + FP8 quantization prologue before wo.
_PREFILL_VUP_FP8_MIN_ROWS = 256
# Maximum decode tokens per step served by the persistent CuTe DSL MoE engine:
# TP4 (moe_inter=1536) caps at 4 tokens; TP8 (768) and TP16 (384) serve up to 8.
_ML4_MOE_ENGINE_MAX_TOKENS = 8
_ML4_MOE_ENGINE_MAX_TOKENS_TP4 = 4
_ML4_MOE_TP4_INTER = 1536
_ML4_MOE_TP16_INTER = 384
_ML4_MOE_AR_PUSH_ROWS_TP16 = frozenset({2, 3, 4, 7})
# Maximum decode tokens for fused wq+ssmax+rope epilogue (mma_n=8 bucket) and wo 128b AR-push.
_ML4_WQ_SSMAX_MAX_TOKENS = 8
_ML4_WO_AR_PUSH_MIN_TOKENS_TP16 = 4
_ML4_WO_AR_PUSH_MAX_TOKENS = 16
# Upper context workspace ceiling (1.125 GiB): holds one 1M-context request whole and keeps
# layer 35's shared NoPE latent cached across all 9 sharer layers up to 512K context KV.
_CTX_WORKSPACE_MAX_ROWS = 1 << 20
# Small-context query-row crossover below which unpadded paged-FP8 `cute_dsl_ds_mla_sparse_decode`
# beats `ds_mla_dequant_gather_tiled` + 64-head `flash_mla_sparse_prefill`.
_CTX_SMALL_DECODE_BASE_ROWS = 256
_CTX_SMALL_DECODE_MAX_ROWS = 1024
# Minimum context query rows and total indexer logit work (tc * n_k) for model-side TP query-split.
_IX_QSPLIT_MIN_ROWS = 64
_IX_QSPLIT_MIN_WORK = 60_000_000
# Token-count envelope for TP4 fused dual-addend SHARP/Lamport all-reduce + residual + RMSNorm.
_SHARP_AR_MIN_ROWS = 32
_SHARP_AR_MAX_ROWS = 8192
_UNSET = object()


def _ctx_workspace_rows(md) -> int:
    """Held context workspace rows: up to `max_seq_len` clamped to `[2**19, 2**20]`."""
    if md.max_num_tokens <= _CTX_SMALL_DECODE_BASE_ROWS:
        return 0
    ceiling = min(max(md.max_seq_len, _CTX_WORKSPACE_ROWS), _CTX_WORKSPACE_MAX_ROWS)
    return min(2 * _most_ctx_kv(md), ceiling)


def _ctx_small_decode_threshold(n_kv: int) -> int:
    """Query-row crossover below which direct paged-FP8 decode beats workspace prefill."""
    return min(_CTX_SMALL_DECODE_MAX_ROWS, _CTX_SMALL_DECODE_BASE_ROWS + (n_kv >> 10))


def _ml4_moe_engine_max_tokens(moe_inter: int) -> int:
    """Maximum decode tokens per step served by ``ml4_moe_engine`` for this TP width."""
    if moe_inter == _ML4_MOE_TP4_INTER:
        return _ML4_MOE_ENGINE_MAX_TOKENS_TP4
    return _ML4_MOE_ENGINE_MAX_TOKENS


def _build_moe_engines(
    core: "MistralLarge4TpModelingV2",
    layers: list[SimpleNamespace],
    dev: torch.device,
) -> tuple[dict[int, Ml4MoeState], dict[int, dict[int, Ml4MoeHandle]]]:
    """Prebuild frozen :class:`Ml4MoeHandle` tables for low-M decode token counts at load."""
    states: dict[int, Ml4MoeState] = {}
    bound_by_rows: dict[int, dict[int, Ml4MoeHandle]] = {}
    if (
        dev.type != "cuda"
        or core.hidden != _ML4_MOE_HIDDEN
        or core.moe_inter not in _ML4_MOE_SUPPORTED_INTER
        or core.local_experts != core.num_experts
        or core.expert_offset != 0
    ):
        return states, bound_by_rows
    shared_pretiled: dict[tuple, torch.Tensor] = {}
    cap = _ml4_moe_engine_max_tokens(core.moe_inter)
    max_rows = min(cap, core.max_num_tokens or cap)
    for rows in range(1, max_rows + 1):
        state = Ml4MoeState(
            dev,
            num_tokens=rows,
            inter=core.moe_inter,
            shared_inter=core.moe_inter,
            shared=True,
            locality_mode="none",
            use_pdl=core._use_pdl,
            pretiled=shared_pretiled,
        )
        bound: dict[int, Ml4MoeHandle] = {}
        for L in layers:
            if L.moe is None:
                continue
            m = L.moe
            bound[L.index] = state.layer(
                m.fc1_w,
                m.fc1_s,
                m.fc2_w,
                m.fc2_s,
                m.out1_gate,
                m.out1,
                m.out2,
                m.router_raw,
                m.gscale,
                shared_weights=(L.mlp_gu, L.mlp_gu_s_r128c4, L.mlp_dn, L.mlp_dn_s_r128c4),
            )
        states[rows] = state
        bound_by_rows[rows] = bound
        if bound:
            state.precompile(next(iter(bound.values())))
    return states, bound_by_rows


def _cublas_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    return cublas_mm(x, weight.t(), bias, None)


def _run_parallel_in_capture(
    fn0, fn1, fork_ev: torch.cuda.Event, join_ev: torch.cuda.Event, side: torch.cuda.Stream
):
    """Overlap ``fn1`` on ``side`` beside ``fn0`` on the main stream during CUDA-graph capture."""
    if not torch.cuda.is_current_stream_capturing():
        return fn0(), fn1()
    fork_ev.record()
    r0 = fn0()
    with torch.cuda.stream(side):
        fork_ev.wait()
        r1 = fn1()
        join_ev.record()
    join_ev.wait()
    return r0, r1


def _wo_ar_push_for_core(core: "MistralLarge4TpModelingV2") -> tuple | None:
    """Return ``wo`` 128-bit multicast AR-push tuple for TP4/TP16 when skip-publish is available.

    TP8 (``wo=(6144, 1024), split=2``) is intentionally excluded: silicon A/B on 2N/8G GB300
    proved post-cluster sparse ``multimem.st`` regresses ``+30.9 us/72L`` at ``M=4`` and
    ``+18.3 us/72L`` at ``M=8`` vs coalesced 1-shot Lamport ``fused`` publish.
    """
    lamport = getattr(core, "_lamport", None)
    if (
        core.tp_size in (4, 16)
        and lamport is not None
        and getattr(lamport, "fused_skip_publish", None) is not None
        and getattr(lamport, "fused_quant_skip_publish", None) is not None
    ):
        return ar_push_tuple_from_lamport(lamport, ar_push=2)
    return None


def _wo_ar_for_rows(wo_ar: tuple | None, tp_size: int, rows: int) -> tuple | None:
    if wo_ar is None or rows > _ML4_WO_AR_PUSH_MAX_TOKENS:
        return None
    if tp_size == 16 and rows < _ML4_WO_AR_PUSH_MIN_TOKENS_TP16:
        return None
    return wo_ar


def _precompile_target_gemv(
    core: "MistralLarge4TpModelingV2", layers: list[SimpleNamespace]
) -> None:
    """Precompile low-M FP8 GEMV and fused indexer Q-side kernels ahead of CUDA-graph capture."""
    if not layers or not layers[0].wq.is_cuda or torch.cuda.is_current_stream_capturing():
        return
    L0 = layers[0]
    wo_ar = _wo_ar_push_for_core(core)
    dense_layer = next((L for L in layers if L.moe is None), None)
    moe_layer = next((L for L in layers if L.moe is not None), None)
    ix_layer = next((L for L in layers if L.indexer is not None), None)
    m_buckets = [w for w in _ML4_GEMV_MMA_WIDTHS if w <= core.max_num_tokens]
    if 0 < core.max_num_tokens <= _ML4_GEMV_MAX_TOKENS and core.max_num_tokens not in m_buckets:
        m_buckets.append(core.max_num_tokens)
    pdl = core._use_pdl
    for m in sorted(set(m_buckets)):
        precompile_ml4_gemv(L0.wq, L0.wq_s_r128c4, m, use_pdl=pdl)
        precompile_ml4_gemv(L0.wo, L0.wo_s_r128c4, m, use_pdl=pdl)
        if _wo_ar_for_rows(wo_ar, core.tp_size, m) is not None:
            precompile_ml4_gemv(L0.wo, L0.wo_s_r128c4, m, ar=wo_ar, use_pdl=pdl)
        if dense_layer is not None:
            precompile_ml4_gemv(dense_layer.mlp_gu, dense_layer.mlp_gu_s_r128c4, m, use_pdl=pdl)
            precompile_ml4_gemv(
                dense_layer.mlp_dn, dense_layer.mlp_dn_s_r128c4, m, x_swiglu=True, use_pdl=pdl
            )
            precompile_ml4_gemv(
                dense_layer.mlp_dn, dense_layer.mlp_dn_s_r128c4, m, x_swiglu=False, use_pdl=pdl
            )
        if moe_layer is not None:
            precompile_ml4_gemv(moe_layer.mlp_gu, moe_layer.mlp_gu_s_r128c4, m, use_pdl=pdl)
            precompile_ml4_gemv(
                moe_layer.mlp_dn, moe_layer.mlp_dn_s_r128c4, m, x_swiglu=True, use_pdl=pdl
            )
            precompile_ml4_gemv(
                moe_layer.mlp_dn, moe_layer.mlp_dn_s_r128c4, m, x_swiglu=False, use_pdl=pdl
            )
        if ix_layer is not None:
            precompile_ml4_gemv(
                ix_layer.indexer.wq_b, ix_layer.indexer.wq_b_s_r128c4, m, use_pdl=pdl
            )
    if moe_layer is not None and core.max_num_tokens >= _FUSED_FP8_SHARED_MIN_ROWS:
        shared_hi = min(_FUSED_FP8_SHARED_MAX_ROWS, core.max_num_tokens)
        precompile_fused_fp8_shared_expert_low_m(
            moe_layer.mlp_gu,
            moe_layer.mlp_dn,
            range(_FUSED_FP8_SHARED_MIN_ROWS, shared_hi + 1),
            use_pdl=pdl,
        )
    ssmax_buckets = [
        w for w in _ML4_GEMV_MMA_WIDTHS if w <= min(_ML4_WQ_SSMAX_MAX_TOKENS, core.max_num_tokens)
    ]
    if (
        0 < core.max_num_tokens <= _ML4_WQ_SSMAX_MAX_TOKENS
        and core.max_num_tokens not in ssmax_buckets
    ):
        ssmax_buckets.append(core.max_num_tokens)
    use_q_absorb = (
        core.heads in _ML4_Q_ABSORB_HEADS
        and core.kv_lora == 512
        and core.qk_dim == 128
        and core.rope_dim == 64
    )
    for m in sorted(set(ssmax_buckets)):
        if not use_q_absorb:
            precompile_ml4_gemv(
                L0.wq, L0.wq_s_r128c4, m, ssmax_rope=True, ssmax_apply_rope=True, use_pdl=pdl
            )
        precompile_ml4_gemv(L0.wq, L0.wq_s_r128c4, m, ssmax_rope=False, use_pdl=pdl)
    if (
        core.kv_lora == 512
        and core.qk_dim == 128
        and core.rope_dim == 64
        and serves_q_absorb(L0.wq.shape[0], L0.wq.shape[1], 1)
    ):
        precompile_q_absorb(L0.wq, L0.wq_s_r128c4, True, pos_dtype=torch.int32, use_pdl=pdl)
        precompile_q_absorb(L0.wq, L0.wq_s_r128c4, False, pos_dtype=torch.int32, use_pdl=pdl)
    if ix_layer is not None and core.hidden % 2048 == 0:
        precompile_ix_wk_wp(
            core.hidden, L0.wq.device, pos_dtype=torch.int32, use_pdl=pdl, include_wp=False
        )
        if getattr(ix_layer.indexer, "wp", None) is None:
            precompile_ix_wk_wp(
                core.hidden, L0.wq.device, pos_dtype=torch.int32, use_pdl=pdl, include_wp=True
            )
    if use_q_absorb and core.max_num_tokens > 0:
        qa_rows = [1] + ([17] if core.max_num_tokens > 16 else [])
        dummy_rope = torch.zeros((1, core.rope_dim), dtype=torch.float32, device=L0.wq.device)
        dummy_kb_64 = torch.zeros(
            (core.heads, core.rope_dim, core.kv_lora),
            dtype=L0.attn_norm.dtype,
            device=L0.wq.device,
        )
        dummy_kb_128 = (
            torch.zeros(
                (core.heads, core.qk_dim, core.kv_lora),
                dtype=L0.attn_norm.dtype,
                device=L0.wq.device,
            )
            if core.max_num_tokens > _ML4_WQ_SSMAX_MAX_TOKENS
            else None
        )
        for m_warm in qa_rows:
            dummy_q = torch.zeros(
                (m_warm, core.heads, core.qk_dim), dtype=L0.attn_norm.dtype, device=L0.wq.device
            )
            dummy_pos = torch.zeros((m_warm,), dtype=torch.int32, device=L0.wq.device)
            dummy_fq = torch.empty(
                (m_warm, core.heads, core.lat_dim), dtype=L0.attn_norm.dtype, device=L0.wq.device
            )
            ssmax_q_absorb_rope(
                dummy_q,
                dummy_kb_64,
                dummy_pos,
                L0.ssmax_s,
                L0.ssmax_b,
                dummy_fq,
                True,
                rope_table=dummy_rope,
                use_pdl=pdl,
            )
            if dummy_kb_128 is not None:
                ssmax_q_absorb_rope(
                    dummy_q,
                    dummy_kb_128,
                    dummy_pos,
                    L0.ssmax_s,
                    L0.ssmax_b,
                    dummy_fq,
                    False,
                    use_pdl=pdl,
                )
    if core.max_num_tokens > _ML4_WQ_SSMAX_MAX_TOKENS:
        dummy_q = torch.zeros(
            (1, core.heads, core.qk_dim), dtype=L0.attn_norm.dtype, device=L0.wq.device
        )
        dummy_pos = torch.zeros((1,), dtype=torch.int32, device=L0.wq.device)
        dummy_fq = torch.empty(
            (1, core.heads, core.lat_dim), dtype=L0.attn_norm.dtype, device=L0.wq.device
        )
        dummy_rope = torch.zeros((1, core.rope_dim), dtype=torch.float32, device=L0.wq.device)
        ssmax_scaling_fused_q(
            dummy_q,
            dummy_pos,
            L0.ssmax_s,
            L0.ssmax_b,
            dummy_q,
            dummy_fq[..., core.kv_lora :],
            True,
            rope_table=dummy_rope,
            use_pdl=pdl,
        )
        ssmax_scaling_fused_q(
            dummy_q,
            dummy_pos,
            L0.ssmax_s,
            L0.ssmax_b,
            dummy_q,
            dummy_fq[..., core.kv_lora :],
            False,
            use_pdl=pdl,
        )
    if ix_layer is not None and core.max_num_tokens > 0:
        for m_ix in (4, _ML4_IXQ_DEFAULT_MAX_TOKENS):
            if m_ix == 4 or core.max_num_tokens > 4:
                precompile_ml4_ix_q_fused(
                    ix_layer.indexer.wq_b,
                    ix_layer.indexer.wq_b_s_r128c4,
                    min(m_ix, core.max_num_tokens),
                    inline_wp=True,
                    use_pdl=pdl,
                )
        if core.max_num_tokens >= _ML4_IXQ_TRITON_MIN_TOKENS:
            dummy_x = torch.zeros(
                (_ML4_IXQ_TRITON_MIN_TOKENS, core.hidden),
                dtype=L0.attn_norm.dtype,
                device=L0.wq.device,
            )
            layer_norm_fp8_quantize_dg(
                dummy_x,
                ix_layer.indexer.q_norm_w,
                ix_layer.indexer.q_norm_b,
                core.idx_eps,
                use_pdl=core._use_pdl,
            )


def _layer_views(
    core: "MistralLarge4TpModelingV2", *, prepare_r128c4: bool = False
) -> list[SimpleNamespace]:
    """Every layer's operands, as the views the entries read: GEMM operands transposed (`.t()`,
    the column-major `[K, N]` cuBLAS and the FP8 GEMM read), the FP8 scale storage transposed to
    the MN-major operand (plus precomputed R128c4 uint8 scales when `prepare_r128c4=True` for
    low-M decode GEMV and fused indexer Q), `wkv_b` split into the absorption pair, and the NVFP4
    MoE's call scalars (`_moe_scalars`). `next_norm` is the next layer's input norm, the final norm
    after the last layer. A sharer's absorption pair is its own `wkv_b`; its latent is its
    source's."""
    w = core.w
    heads, v_dim, kv_lora = core.heads, core.v_dim, core.kv_lora
    layers = []
    for i in range(core.num_layers):
        p = f"l{i}_"
        nope = core.qk_dim if core.nope_layer[i] else core.nope
        kvb = w[p + "wkv_b"]
        hn = heads * nope
        owner = core.kv_source[i] == i
        v_b, v_b_t = prepare_decode_v_b(kvb, heads, nope, v_dim, kv_lora)
        ix = None
        if core.full_indexer[i]:
            ix_wq_b_s = w[p + "ix_wq_b_s"].t()
            ix = SimpleNamespace(
                q_norm_w=w[p + "ix_q_norm_w"],
                q_norm_b=w[p + "ix_q_norm_b"],
                wq_b=w[p + "ix_wq_b"],
                wq_b_s=ix_wq_b_s,
                wq_b_s_r128c4=(
                    prepare_r128c4_weight_scale(ix_wq_b_s, w[p + "ix_wq_b"].shape[1])
                    if prepare_r128c4
                    else None
                ),
                wk_wp=w[p + "ix_wk_wp"].t(),
                wp=w[p + "ix_wk_wp"][w[p + "ix_k_norm_w"].shape[0] :].contiguous(),
                k_norm_w=w[p + "ix_k_norm_w"],
                k_norm_b=w[p + "ix_k_norm_b"],
                ssmax_s=w[p + "ix_ssmax_s"],
                ssmax_b=w[p + "ix_ssmax_b"],
                rope=not core.indexer_nope[i],
            )
        moe = None
        if i >= core.dense_layers:
            moe = SimpleNamespace(
                router=w[p + "router"].t(),
                router_raw=w[p + "router"],
                fc1_w=w[p + "fc1_w"],
                fc1_s=w[p + "fc1_s"],
                fc2_w=w[p + "fc2_w"],
                fc2_s=w[p + "fc2_s"],
                **vars(_moe_scalars(w[p + "isc1"], w[p + "isc2"], w[p + "ws2_13"], w[p + "ws2_2"])),
            )
        wq_s = w[p + "wq_s"].t()
        wo_s = w[p + "wo_s"].t()
        mlp_gu_s = w[p + "mlp_gu_s"].t()
        mlp_dn_s = w[p + "mlp_dn_s"].t()
        layers.append(
            SimpleNamespace(
                index=i,
                rope=not core.nope_layer[i],
                nope=nope,
                owner=owner,
                kv_source=core.kv_source[i],
                attn_norm=w[p + "attn_norm"],
                wq=w[p + "wq"],
                wq_s=wq_s,
                wq_s_r128c4=(
                    prepare_r128c4_weight_scale(wq_s, w[p + "wq"].shape[1])
                    if prepare_r128c4
                    else None
                ),
                ssmax_s=w[p + "ssmax_s"],
                ssmax_b=w[p + "ssmax_b"],
                wkv_a=w[p + "wkv_a"].t() if owner else None,
                kv_norm=w[p + "kv_a_norm"] if owner else None,
                k_b=kvb[:hn].reshape(heads, nope, kv_lora),
                v_b=v_b,
                v_b_t=v_b_t,
                wo=w[p + "wo"],
                wo_s=wo_s,
                wo_s_r128c4=(
                    prepare_r128c4_weight_scale(wo_s, w[p + "wo"].shape[1])
                    if prepare_r128c4
                    else None
                ),
                ffn_norm=w[p + "ffn_norm"],
                mlp_gu=w[p + "mlp_gu"],
                mlp_gu_s=mlp_gu_s,
                mlp_gu_s_r128c4=(
                    prepare_r128c4_weight_scale(mlp_gu_s, w[p + "mlp_gu"].shape[1])
                    if prepare_r128c4
                    else None
                ),
                mlp_dn=w[p + "mlp_dn"],
                mlp_dn_s=mlp_dn_s,
                mlp_dn_s_r128c4=(
                    prepare_r128c4_weight_scale(mlp_dn_s, w[p + "mlp_dn"].shape[1])
                    if prepare_r128c4
                    else None
                ),
                indexer=ix,
                moe=moe,
                next_norm=(
                    w[f"l{i + 1}_attn_norm"] if i + 1 < core.num_layers else w["final_norm"]
                ),
            )
        )
    return layers


class MistralLarge4TpModelingV2(DecoderModel):
    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        self.tp_rank = mapping.tp_rank
        self.tp_size = mapping.tp_size
        # The context selection's gather group: the TP ranks, in the order the engine sizes
        # their query shares and the gather concatenates them.
        self.tp_group = list(mapping.tp_group)
        self._use_pdl = get_env_enable_pdl()

        self.num_layers = cfg.num_hidden_layers
        self.hidden = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        self.heads = cfg.num_attention_heads // mapping.tp_size
        self.nope = cfg.qk_nope_head_dim
        self.rope_dim = cfg.qk_rope_head_dim
        # A NoPE layer spends the rope dims on nope: the query head stays this wide.
        self.qk_dim = self.nope + self.rope_dim
        self.v_dim = cfg.v_head_dim
        self.kv_lora = cfg.kv_lora_rank
        self.lat_dim = self.kv_lora + self.rope_dim
        # Every layer's softmax scale, NoPE layers included: qk_head_dim**-0.5, no YaRN
        # temperature (its magnitude is 1).
        self.softmax_scale = self.qk_dim**-0.5

        self.nope_layer = [bool(f) for f in cfg.nope_layer_flags]
        self.indexer_nope = [bool(f) for f in cfg.indexer_nope_layer_flags]
        self.kv_source = [int(s) for s in cfg.kv_source_layers]
        # An owner some later layer attends over (layer 35): a step whose context KV fits the
        # held workspace twice keeps its gather there for the sharers; a longer one has each
        # sharer gather its source's rows again (`_ctx_workspace`).
        self.shared_source = [
            any(s == i and j != i for j, s in enumerate(self.kv_source))
            for i in range(self.num_layers)
        ]
        self.full_indexer = [role == "full" for role in cfg.index_sharing]
        # A 'shared' layer attends with the most recent full layer's selection: each target
        # keeps one selection buffer per step, which every full layer overwrites in order.
        self.indexer_layers = [i for i in range(self.num_layers) if self.full_indexer[i]]

        self.idx_heads = cfg.index_n_heads
        self.idx_dim = cfg.index_head_dim
        self.idx_topk = cfg.index_topk
        self.idx_eps = cfg.indexer_norm_eps
        # The indexer's softmax scale and head average: its scorers take none, so the q side
        # folds both into the head weights together with the q quantization scale.
        self.idx_weight_scale = self.idx_dim**-0.5 * self.idx_heads**-0.5

        self.dense_layers = cfg.first_k_dense_replace
        self.num_experts = cfg.n_routed_experts
        self.topk = cfg.num_experts_per_tok
        # The routed experts' tensor-parallel split: every expert this rank answers for (all of
        # them at moe_ep_size 1, at offset 0), each at its moe_intermediate_size / moe_tp_size
        # slice of the intermediate -- the width the weight table declares and the runner runs.
        self.moe_inter = cfg.moe_intermediate_size // mapping.moe_tp_size
        self.local_experts = self.num_experts // mapping.moe_ep_size
        self.expert_offset = self.local_experts * mapping.moe_ep_rank
        # capacity: max_num_tokens -- the collective's peer buffers and the MoE autotuner's
        # largest bucket.
        self.max_num_tokens = model_config.max_num_tokens
        # The rope tables' first size; grown on the first step to the engine's max_seq_len.
        self.rope_rows = model_config.max_seq_len or cfg.max_position_embeddings

        self.w = _weights.MODEL_WEIGHTS.declare(_weights.MODEL_WEIGHTS.dims(self))

        self._rope: SimpleNamespace | None = None
        self._derived_for = None
        self._ix_k = None
        self._ix_k_checked = False
        self._pool_row: list[int] = []
        self._stride_factor = 0
        self._max_ctx_len = 0
        self.tp_pg = None
        # The engine's sizes, fixed on the first step (`_derive_first_step`).
        self.prefill_logits_budget = 0
        self.ctx_workspace_rows = 0
        # The decode top-k selector handle.
        self._ix_topk_selector = None
        self._hist_workspace = None
        self._hist_buffers: dict[int, dict] = {}
        self._iss_logged_capture: set[int] = set()
        self._persistent_tp4_ws: ML4PersistentDecodeWorkspace | None = None
        self._sharp_ar_ws: SharpARWorkspace | None = None
        self._prefill = self._decode = self._decode_low_m = None

    def initialize_dummy_state(self, low: float, high: float, seed: int) -> None:
        """Fill packed UE8M0 FP8 weight scales (`int32`) skipped by `initialize_dummy_weights`."""
        for param in self.w.values():
            if param.dtype == torch.int32:
                param.data.fill_(0x7F7F7F7F)

    def post_load_weights(self) -> None:
        """Derive what the weights fix, build the kernels and the collectives, then the
        targets.

        Named for the shell hook that drives it. Everything compiles here or on the first
        (eager) step: a first compile inside a CUDA-graph capture breaks the graph.
        """
        if self._prefill is not None:
            return
        dev = torch.cuda.current_device()
        self.build_kernels(dev)
        # Collective: every rank builds it with the same arguments. The peer buffers hold
        # the whole token budget, so one workspace serves every closing collective.
        self._lamport = build_lamport_workspace(
            self.hidden,
            self.eps,
            self.max_num_tokens,
            self.tp_rank,
            self.tp_size,
            add_second_input=True,
            skip_publish=True,
            use_pdl=self._use_pdl,
        )
        # The selection gather's communicator flavor, as the engine's own collectives pick it:
        # the MPI session's, or the TP process group's when MPI is disabled.
        mapping = self.model_config.mapping
        if hist_topk_supported(mapping):
            self._hist_workspace = build_hist_topk_workspace(
                self.tp_rank, self.tp_size, use_pdl=self._use_pdl
            )
            if self._hist_workspace is not None and self.tp_rank == 0:
                logger.info(
                    f"[ML4-ISS-CuTe] initialized ISS-{self.tp_size} workspace "
                    f"(max_shard={max_shard_for_world(self.tp_size)}, "
                    f"l_thresh_b1={iss_l_thresh(self.tp_size, 1)}, "
                    f"b2={iss_l_thresh(self.tp_size, 2)}, "
                    f"b3+={iss_l_thresh(self.tp_size, 3)})"
                )
        self.tp_pg = mapping.tp_group_pg.boxed() if mpi_disabled() else None
        if (
            resolved_disagg_role() != "context"
            and self.tp_size == 4
            and self.hidden == 6144
            and self.num_experts == 128
            and self.topk == 4
            and self.local_experts == self.num_experts
            and self.expert_offset == 0
            and self.max_num_tokens >= _PERSISTENT_TP4_MIN_ROWS
            and torch.cuda.get_device_capability(dev) == (10, 3)
        ):
            self._persistent_tp4_ws = build_persistent_tp4_workspace(
                self.tp_rank,
                self.tp_size,
                self.local_experts,
                self.moe_inter,
                max_m=min(self.max_num_tokens, _PERSISTENT_TP4_MAX_ROWS),
                eps=self.eps,
                use_pdl=self._use_pdl,
                device=torch.device("cuda", dev),
            )
        if (
            self.tp_size == 4
            and self.hidden == 6144
            and self.max_num_tokens >= _SHARP_AR_MIN_ROWS
            and torch.cuda.get_device_capability(dev) == (10, 3)
        ):
            self._sharp_ar_ws = build_sharp_ar_workspace(
                self.tp_rank,
                self.tp_size,
                max_rows=min(self.max_num_tokens, _SHARP_AR_MAX_ROWS),
                eps=self.eps,
                use_pdl=self._use_pdl,
            )
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)
        self._decode_low_m = LowMDecodeTarget(self, self._decode)

    def build_kernels(self, dev: int) -> None:
        """The rank-local derivations: the rope tables, the generation rows' sparse decode
        at this rank's heads, and both K-cache layouts."""
        self._rope = _rope_tables(
            self.model_config.pretrained_config,
            self.w["lerope_alpha"],
            self.rope_rows,
            self.w["final_norm"].dtype,
            self.w["final_norm"].device,
            identity_rows=1,
        )
        self._mla_decode = build_ds_mla_decode(dev, num_heads=self.heads, use_pdl=self._use_pdl)
        self._ix_k = {
            contiguous: build_ix_k_cache(
                dev, is_neox=False, cache_contiguous=contiguous, use_pdl=self._use_pdl
            )
            for contiguous in (False, True)
        }

    def _derive_first_step(self, md) -> None:
        """What depends on values the engine resolves, fixed on the first step it hands over
        (eager, ahead of any capture) and again for a replaced KV cache manager."""
        if md.kv_cache_manager is self._derived_for:
            return
        dev = torch.cuda.current_device()
        mgr = md.kv_cache_manager
        # The pool layout is the KV cache manager's, which routing cannot see; every latent
        # op here reads and writes fp8_ds_mla rows addressed by owner row.
        if getattr(mgr, "latent_layout", None) != _LATENT_LAYOUT:
            raise RuntimeError(
                f"this target attends over an {_LATENT_LAYOUT} latent pool with owner-only "
                f"pages (MistralLarge4CacheManager); the engine built {type(mgr).__name__} "
                f"with layout {getattr(mgr, 'latent_layout', None)!r}. Use KV cache manager V2 "
                "and kv_cache_config.dtype auto, fp8 or fp8_ds_mla."
            )
        if list(mgr.kv_source_layers) != self.kv_source:
            raise RuntimeError("the KV cache manager's kv_source_layers differ from the config's")
        # A table shorter than max_seq_len is read past its end with no check.
        if md.max_seq_len > self._rope.rows:
            self.rope_rows = md.max_seq_len
            self._rope = _rope_tables(
                self.model_config.pretrained_config,
                self.w["lerope_alpha"],
                self.rope_rows,
                self.w["final_norm"].dtype,
                self.w["final_norm"].device,
                identity_rows=1,
            )
        # Layer i reads owner row `_pool_row[i]` (its source's); a block holds every owner's
        # page, so a global row is `block * owners * tpb + row * tpb + offset`.
        self._pool_row = [mgr.latent_pool_row(i) for i in range(self.num_layers)]
        self._stride_factor = len(mgr.kv_owner_layers) * md.tokens_per_block
        # The decode scorer's column count: frozen into a capture, so an engine constant.
        self._max_ctx_len = md.max_seq_len
        # The indexer's prefill logits budget and the held context workspace's rows, from the
        # engine's max_num_tokens, max_num_requests, max_seq_len and runtime features.
        self.prefill_logits_budget = _prefill_logits_budget(md.max_num_tokens, md.max_seq_len)
        self.ctx_workspace_rows = _ctx_workspace_rows(md)
        logger.info(
            f"modeling_v2 Mistral Large 4 NVFP4: sized from the engine: prefill logits budget "
            f"{self.prefill_logits_budget}, context workspace {self.ctx_workspace_rows} rows"
        )
        # The decode selector, by the scorer's column count: dsa_indexer_topk_decode handles
        # cluster_radix (DSpark next_n=4), single-token radix (next_n=1), and fallback.
        # MV2-EXCEPTION(modelcore): max_seq_len and KV cache layout are finalized by the engine
        # on the first step; fixed once here and never re-derived on subsequent steps.
        self._ix_topk_selector = build_decode_topk_selector(
            dev,
            self._max_ctx_len,
            self.idx_topk,
            use_pdl=self._use_pdl,
            verify_columns=_TOPK_VERIFY_COLUMNS,
            verify_rows=_TOPK_VERIFY_ROWS,
        )
        # Both key-pool layouts: a launcher compiled for a contiguous view addresses a strided
        # one as if it were dense.
        if self._ix_k is None:
            self._ix_k = {
                contiguous: build_ix_k_cache(
                    dev, is_neox=False, cache_contiguous=contiguous, use_pdl=self._use_pdl
                )
                for contiguous in (False, True)
            }
        if (
            self.kv_lora == 512
            and self.rope_dim == 64
            and self.hidden % 2048 == 0
            and md.tokens_per_block > 0
        ):
            precompile_wkv_a_append(
                self.hidden,
                torch.device("cuda", dev),
                tpb=md.tokens_per_block,
                pos_dtype=torch.int32,
                use_pdl=self._use_pdl,
            )
        max_shard = max_shard_for_world(self.tp_size)
        if (
            self._hist_workspace is not None
            and md.tokens_per_block > 0
            and SHARD_ALIGN % md.tokens_per_block == 0
            and shard_capacity(self._max_ctx_len, self.tp_size) <= max_shard
        ):
            cap = hist_topk_logits_width(self._max_ctx_len, self.tp_size)
            if cap > 0:
                dev_t = torch.device("cuda", dev)
                max_b = min(ISS_MAX_BATCH_SIZE, md.max_num_requests or ISS_MAX_BATCH_SIZE)
                for b in range(1, max_b + 1):
                    buf = self._ensure_hist_buffers(b, cap, md.tokens_per_block, dev_t)
                    dummy_lens = torch.ones(b, dtype=torch.int32, device=dev_t)
                    dummy_bt = torch.zeros(
                        (b, buf["shard_block_table"].shape[1]), dtype=torch.int32, device=dev_t
                    )
                    cute_hist_shard_meta(
                        dummy_lens,
                        dummy_bt,
                        buf["shard_ctx"],
                        buf["shard_block_table"],
                        self.tp_size,
                        self.tp_rank,
                        md.tokens_per_block,
                        iss_l_thresh(self.tp_size, b),
                    )
                    paged_mqa_logits_metadata(
                        buf["shard_ctx"].view(-1, 1),
                        DG_SCHEDULE_BLOCK_KV,
                        buf["sms"],
                        buf["schedule"],
                    )
        self._derived_for = md.kv_cache_manager

    def _ensure_hist_buffers(
        self, num_seqs: int, capacity: int, tokens_per_block: int, device: torch.device
    ) -> dict:
        buffers = self._hist_buffers.get(num_seqs)
        if (
            buffers is None
            or buffers["capacity"] < capacity
            or buffers["tokens_per_block"] != tokens_per_block
            or buffers["shard_ctx"].device != device
        ):
            sms = torch.cuda.get_device_properties(device).multi_processor_count
            buffers = dict(
                capacity=capacity,
                tokens_per_block=tokens_per_block,
                shard_ctx=torch.zeros(num_seqs, dtype=torch.int32, device=device),
                shard_block_table=torch.zeros(
                    (num_seqs, -(-capacity // tokens_per_block)), dtype=torch.int32, device=device
                ),
                schedule=torch.zeros((sms + 1, 2), dtype=torch.int32, device=device),
                sms=sms,
            )
            self._hist_buffers[num_seqs] = buffers
        return buffers

    def _prepare_iss_step(self, step: dict, rows: int, skip_gen: bool) -> dict | None:
        num_seqs = step["num_seqs"]
        tokens_per_block = step["tokens_per_block"]
        if not should_use_iss(
            self._max_ctx_len,
            num_seqs,
            rows,
            self.tp_size,
            tokens_per_block,
            has_workspace=self._hist_workspace is not None,
            skip_gen=skip_gen,
        ):
            return None
        cap = hist_topk_logits_width(self._max_ctx_len, self.tp_size)
        l_thresh = iss_l_thresh(self.tp_size, num_seqs)
        kv_lens_cuda = step["kv_lens_cuda"][:num_seqs]
        buffers = self._ensure_hist_buffers(num_seqs, cap, tokens_per_block, kv_lens_cuda.device)
        buffers["l_thresh"] = l_thresh
        if torch.cuda.is_current_stream_capturing() and self.tp_rank == 0:
            if rows not in self._iss_logged_capture:
                self._iss_logged_capture.add(rows)
                logger.info(
                    f"[ML4-ISS-CuTe] captured ISS-{self.tp_size} decode graph: "
                    f"B={num_seqs}, rows={rows}, cap={cap}, max_ctx_len={self._max_ctx_len}, "
                    f"l_thresh={l_thresh}, tpb={tokens_per_block}"
                )
        cute_hist_shard_meta(
            kv_lens_cuda,
            step["indexer_k_cache_block_offsets"][:num_seqs],
            buffers["shard_ctx"],
            buffers["shard_block_table"],
            self.tp_size,
            self.tp_rank,
            tokens_per_block,
            l_thresh,
        )
        paged_mqa_logits_metadata(
            buffers["shard_ctx"].view(-1, 1),
            DG_SCHEDULE_BLOCK_KV,
            buffers["sms"],
            buffers["schedule"],
        )
        return buffers

    def _select_target(self, attn_metadata) -> "PrefillTarget | LowMDecodeTarget | DecodeTarget":
        """Which target runs this step: one host-side integer read. A mixed batch goes to
        prefill, so prefill is the general case and decode the specialization that may assume
        it has no context rows. Decode steps whose row count has a built persistent MoE engine
        run on `LowMDecodeTarget`; others (including context-role workers) run on `DecodeTarget`."""
        if attn_metadata.num_contexts != 0:
            return self._prefill
        if attn_metadata.num_tokens in self._decode._moe_layers:
            return self._decode_low_m
        return self._decode

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        lora_params: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Derive what the first step fixes, then route."""
        self._derive_first_step(attn_metadata)
        return self._select_target(attn_metadata).forward(
            attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            lora_params=lora_params,
            **kwargs,
        )


def _dspark_block(
    core: MistralLarge4TpModelingV2,
    draft: "DraftModel",
    noise_embedding: torch.Tensor,
    query_positions: torch.Tensor,
    num_ctx_per_req: torch.Tensor,
    ctx_cache_batch_idx: torch.Tensor,
    ctx_kv_cache,
    ctx_page_table: torch.Tensor,
) -> torch.Tensor:
    """Three BF16 DSpark draft layers over the paged context window and query block."""
    draft._build_fused_kv_buffers()
    draft._ensure_rope()
    batch, block, hidden = noise_embedding.shape
    rows = batch * block
    query = torch.empty(
        batch,
        block,
        core.heads,
        core.lat_dim,
        dtype=noise_embedding.dtype,
        device=noise_embedding.device,
    )
    values = torch.empty(
        rows, core.heads, core.v_dim, dtype=noise_embedding.dtype, device=noise_embedding.device
    )
    if not noise_embedding.is_cuda:
        residual = noise_embedding.reshape(rows, hidden).clone()
        normalized = torch.empty_like(residual)
        x = flashinfer_rmsnorm(residual, draft._layers[0].attn_norm, core.eps)
        page_size = ctx_kv_cache[0].shape[3]
        for i, layer in enumerate(draft._layers):
            q = cublas_mm(x, layer.q, None, None).view(batch, block, core.heads, core.qk_dim)
            bmm_out(
                q[..., : core.nope].reshape(rows, core.heads, core.nope).transpose(0, 1),
                layer.k_b,
                query[..., : core.kv_lora].view(rows, core.heads, core.kv_lora).transpose(0, 1),
            )
            query[..., core.kv_lora :].copy_(draft._rotate(q[..., core.nope :], query_positions))
            kv = cublas_mm(x, layer.kv_a, None, None).view(batch, block, core.lat_dim)
            block_kv = torch.cat(
                (
                    flashinfer_rmsnorm(kv[..., : core.kv_lora], layer.kv_norm, core.eps),
                    draft._rotate(kv[..., core.kv_lora :], query_positions),
                ),
                dim=-1,
            )
            pool = ctx_kv_cache[i][:, 0, 0]
            latent = torch.empty(
                batch, block, core.heads, core.kv_lora, dtype=query.dtype, device=query.device
            )
            for b in range(batch):
                length = int(num_ctx_per_req[b])
                start = max(length - draft.window, 0)
                if length > start:
                    pos = torch.arange(start, length, device=query.device)
                    pages = ctx_page_table[ctx_cache_batch_idx[b], pos // page_size]
                    ctx_kv = pool[pages, pos % page_size]
                    all_kv = torch.cat((ctx_kv, block_kv[b]), dim=0)
                else:
                    all_kv = block_kv[b]
                scores = torch.einsum("qhd,kd->hqk", query[b], all_kv) * core.softmax_scale
                weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
                latent[b] = torch.einsum("hqk,kd->qhd", weights, all_kv[:, : core.kv_lora])
            bmm_out(
                latent.reshape(rows, core.heads, core.kv_lora).transpose(0, 1),
                layer.v_b.transpose(1, 2),
                values.transpose(0, 1),
            )
            partial = cublas_mm(values.reshape(rows, -1), layer.out, None, None)
            o = cute_dsl_allreduce_add_rmsnorm(
                partial, residual, layer.ffn_norm, normalized, core._lamport
            )
            if hasattr(layer, "gate_up"):
                activated = flashinfer_silu_and_mul(cublas_mm(o, layer.gate_up, None, None))
            else:
                gate = cublas_mm(o, layer.gate, None, None)
                up = cublas_mm(o, layer.up, None, None)
                activated = flashinfer_silu_and_mul(torch.cat((gate, up), dim=-1))
            mlp = cublas_mm(activated, layer.down, None, None)
            x = cute_dsl_allreduce_add_rmsnorm(
                mlp, residual, layer.next_norm, normalized, core._lamport
            )
        return x
    residual_in = noise_embedding.reshape(rows, hidden)
    residual = torch.empty_like(residual_in)
    normalized = torch.empty_like(residual_in)
    x = flashinfer_rmsnorm(residual_in, draft._layers[0].attn_norm, core.eps, use_pdl=core._use_pdl)
    flat_positions = query_positions.reshape(rows)
    draft._ensure_kv_stream(noise_embedding.device)
    for i, layer in enumerate(draft._layers):

        def _q_path():
            q = cublas_mm(x, layer.q, None, None).view(batch, block, core.heads, core.qk_dim)
            bmm_out(
                q[..., : core.nope].reshape(rows, core.heads, core.nope).transpose(0, 1),
                layer.k_b,
                query[..., : core.kv_lora].view(rows, core.heads, core.kv_lora).transpose(0, 1),
            )
            triton_query_rope_tail(
                q.view(rows, core.heads * core.qk_dim),
                flat_positions,
                draft._rope.indexer,
                query,
                nope=core.nope,
            )

        def _kv_path():
            kv = cublas_mm(x, layer.kv_a, None, None)
            return triton_latent_tail(
                kv,
                layer.kv_norm.view(1, core.kv_lora),
                core.eps,
                flat_positions,
                draft._rope.indexer,
                kv.new_empty((batch, block, core.lat_dim)),
            )

        _, block_kv = _run_parallel_in_capture(
            _q_path, _kv_path, draft._kv_fork, draft._kv_join, draft._kv_stream
        )
        latent = triton_draft_attention(
            query,
            ctx_kv_cache[i][:, 0, 0],
            ctx_page_table,
            ctx_cache_batch_idx,
            num_ctx_per_req,
            block_kv,
            core.softmax_scale,
            draft.window,
        )
        bmm_out(
            latent.reshape(rows, core.heads, core.kv_lora).transpose(0, 1),
            layer.v_b.transpose(1, 2),
            values.transpose(0, 1),
        )
        partial = cublas_mm(values.reshape(rows, -1), layer.out, None, None)
        if i == 0:
            o = cute_dsl_allreduce_add_rmsnorm(
                partial,
                residual_in,
                layer.ffn_norm,
                normalized,
                core._lamport,
                residual_out=residual,
            )
        else:
            o = cute_dsl_allreduce_add_rmsnorm(
                partial, residual, layer.ffn_norm, normalized, core._lamport
            )
        activated = flashinfer_silu_and_mul(cublas_mm(o, layer.gate_up, None, None))
        mlp = cublas_mm(activated, layer.down, None, None)
        x = cute_dsl_allreduce_add_rmsnorm(
            mlp, residual, layer.next_norm, normalized, core._lamport
        )
    return x


class PrefillTarget:
    """The general case: context rows, and possibly generation rows behind them."""

    # The held context workspace, bf16 [core.ctx_workspace_rows, 576]: allocated on the first
    # context step and held from then on (`_ctx_workspace`).
    _ws_buf: torch.Tensor | None = None
    # The indexer's prefill top-k scratch (`gvr_workspace`, 20 MiB): allocated on the first
    # context step that selects and held, used on the main stream only (`_select_ctx`).
    _gvr_ws: torch.Tensor | None = None

    def __init__(self, core: MistralLarge4TpModelingV2) -> None:
        """Take the per-layer views once, off the real weights. Everything an engine value
        fixes is read off `self.core` at the call."""
        self.core = core
        # Off unless TRTLLM_MODELING_V2_VALIDATE asks for it. Each target owns its own flag:
        # the two `step_args` projections differ, so probing one does not prove the other.
        self._contract_pending = step_contract_enabled()
        self._layers = _layer_views(core)
        self._embed = core.w["embed"]
        self._norm0 = core.w["l0_attn_norm"]

    def _check_step_contract(self, md) -> None:
        """Opt-in first-forward fail-fast: calling `step_args` reads every metadata field this
        target consumes (private trtllm surface). Fixed at engine construction, so once per
        target instance, and off in a served engine."""
        if not self._contract_pending:
            return
        try:
            self.step_args(md)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def step_args(self, md: TrtllmAttentionMetadata) -> dict:
        """The common batch state, plus the context rows': their counts and lengths, the
        indexer's prefill windows and scoring blocks, its query split over the TP ranks and its
        key gather mappings, and the context rope/append op's offsets and their host prefix
        sums."""
        step = _step_common(md, self.core.indexer_layers)
        ctx = md.num_contexts
        step.update(
            num_contexts=ctx,
            num_ctx_tokens=md.num_ctx_tokens,
            seq_lens=md.seq_lens,
            skip_ctx=bool(md.skip_indexer_for_ctx_reqs),
            cu_seqlen_ks=md.cu_seqlen_ks,
            cu_seqlen_ke=md.cu_seqlen_ke,
            indexer_prefill_chunks=md.indexer_prefill_chunks,
            # (q_begin, q_end, per-rank row counts) once a chunked-prefill step's context rows
            # reach the engine's q_split_threshold, None below it: the chunks then cover this
            # rank's rows [q_begin, q_end) only.
            indexer_prefill_q_split=md.indexer_prefill_q_split,
            num_ctx_kv_tokens=md.num_ctx_kv_tokens,
            slot_mapping_fp8_fullkv=md.slot_mapping_fp8_fullkv,
            slot_mapping_scale_fullkv=md.slot_mapping_scale_fullkv,
            **_ctx_kv_offsets(md, ctx),
            **_ctx_host_offsets(md, ctx),
        )
        step["indexer_blocks"] = _indexer_blocks(md.indexer_prefill_chunks, step)
        return step

    # ---- one layer's pieces, context and generation rows ----

    def _linear_fp8(self, x, w, w_s):
        """`x @ w.T`: the bf16 activation quantized 1x128 with power-of-two scales, then the
        DeepGEMM block-scale GEMM against the load-time UE8M0 weight scales."""
        codes, scale = fp8_quantize_1x128_packed_ue8m0(x)
        return fp8_prequantized_swap_ab_gemm(codes, scale, w, w_s, torch.bfloat16, True)

    def _latent(self, x, L, nope_lat):
        """`[RMSNorm(c_kv) | k_pe]`, 576 wide: a RoPE owner's kv_a row, normalized in place; a
        NoPE owner's 512-wide latent normalized into `nope_lat`, whose rope key stays zero."""
        core = self.core
        kv = cublas_mm(x, L.wkv_a)
        if L.rope:
            c_kv = kv[:, : core.kv_lora]
            flashinfer_rmsnorm(c_kv, L.kv_norm, core.eps, out=c_kv, use_pdl=core._use_pdl)
            return kv
        flashinfer_rmsnorm(
            kv, L.kv_norm, core.eps, out=nope_lat[:, : core.kv_lora], use_pdl=core._use_pdl
        )
        return nope_lat

    def _ctx_q_split(self, step, tc: int) -> SimpleNamespace | None:
        """TP query-split plan for context indexer rows, cached once per step on host ints.

        Reuses the engine's ``indexer_prefill_q_split`` when set (switching to uniform allgather
        when per-rank counts are equal). Below the engine threshold, splits context rows across TP
        ranks with a uniform tail-padded allgather once both row count and total logit work exceed
        the empirical GB300 crossover.
        """
        if "ctx_q_split" in step:
            return step["ctx_q_split"]
        core = self.core
        q_split = step["indexer_prefill_q_split"]
        if q_split is not None:
            q_begin, q_end, q_sizes = q_split
            uniform = bool(q_sizes) and all(s == q_sizes[0] for s in q_sizes)
            res = SimpleNamespace(
                q_begin=q_begin,
                q_end=q_end,
                q_sizes=None if uniform else q_sizes,
                per=q_sizes[0] if uniform else 0,
                local_split=False,
            )
            step["ctx_q_split"] = res
            return res
        if core.tp_size > 1 and tc >= _IX_QSPLIT_MIN_ROWS:
            total_work = sum(
                (b.token_end - b.token_start) * max(0, b.k_token_end - b.k_token_start)
                for b in step["indexer_blocks"]
            )
            if total_work >= _IX_QSPLIT_MIN_WORK:
                per = (tc + core.tp_size - 1) // core.tp_size
                q_begin = min(core.tp_rank * per, tc)
                q_end = min(q_begin + per, tc)
                res = SimpleNamespace(
                    q_begin=q_begin,
                    q_end=q_end,
                    q_sizes=None,
                    per=per,
                    local_split=True,
                )
                step["ctx_q_split"] = res
                return res
        step["ctx_q_split"] = None
        return None

    def _indexer_q_side(
        self, x: torch.Tensor, pos: torch.Tensor, kw_w: torch.Tensor, L, table: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """LayerNorm + FP8 wq_b + fused SSMax/RoPE/FP8 quant + head-weight folding for a slice."""
        core = self.core
        ix = L.indexer
        n = x.shape[0]
        if x.is_cuda and n >= _ML4_IXQ_TRITON_MIN_TOKENS and x.shape[1] % 128 == 0:
            codes, scale = layer_norm_fp8_quantize_dg(
                x, ix.q_norm_w, ix.q_norm_b, core.idx_eps, use_pdl=core._use_pdl
            )
            q = torch.reshape(
                fp8_prequantized_swap_ab_gemm(
                    codes, scale, ix.wq_b, ix.wq_b_s, torch.bfloat16, True
                ),
                [n, core.idx_heads, -1],
            )
        else:
            qn = layer_norm(x, ix.q_norm_w, ix.q_norm_b, core.idx_eps)
            q = torch.reshape(self._linear_fp8(qn, ix.wq_b, ix.wq_b_s), [n, core.idx_heads, -1])
        q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
        weights = torch.empty([n, core.idx_heads], dtype=torch.float32, device=x.device)
        return ssmax_indexer_q_side_fused(
            q,
            pos,
            ix.ssmax_s,
            ix.ssmax_b,
            table,
            kw_w,
            core.idx_weight_scale,
            q_fp8,
            weights,
            use_pdl=core._use_pdl,
        )

    def _indexer(self, step, x, pos, L, topk_buf, tc: int, skip_ctx: bool, skip_gen: bool):
        """Append this step's keys to the layer's key pool; select `index_topk` positions per
        row into `topk_buf` for the rows whose phase the engine did not skip. Under query split
        (engine-driven or model-side TP split), each rank computes Q-side and selects for its
        share of context rows only, then allgathers the selections into rows [0, tc)."""
        core = self.core
        ix = L.indexer
        rows = x.shape[0]
        table = core._rope.indexer if ix.rope else core._rope.identity
        kw = cublas_mm(x, ix.wk_wp)
        k_pool = step["ix_pools"][L.index]
        k_pool = cute_dsl_indexer_k_cache_update(
            kw[:, : core.idx_dim], ix.k_norm_w, ix.k_norm_b, pos,
            table.view(-1, 2, core.rope_dim // 2), k_pool,
            step["slot_mapping_fp8"], step["slot_mapping_scale"], rows,
            is_neox=False, compiled=core._ix_k[k_pool.is_contiguous()],
            # Its range check is a host sync: once, on the first (eager) call.
            validate=not core._ix_k_checked,
        )  # fmt: skip
        core._ix_k_checked = True
        ctx_active = bool(tc and not skip_ctx)
        gen = rows - tc
        gen_active = bool(gen and not skip_gen)
        if not ctx_active and not gen_active:
            return
        ctx_q_split = self._ctx_q_split(step, tc) if ctx_active else None
        if ctx_active and gen_active and ctx_q_split is None:
            q_fp8, weights = self._indexer_q_side(x, pos, kw[:, core.idx_dim :], L, table)
            q_fp8_ctx, weights_ctx = q_fp8[:tc], weights[:tc]
            q_fp8_gen, weights_gen = q_fp8[tc:], weights[tc:]
        else:
            q_fp8_ctx = weights_ctx = q_fp8_gen = weights_gen = None
            if ctx_active:
                q_begin = ctx_q_split.q_begin if ctx_q_split is not None else 0
                q_end = ctx_q_split.q_end if ctx_q_split is not None else tc
                if q_end > q_begin:
                    q_fp8_ctx, weights_ctx = self._indexer_q_side(
                        x[q_begin:q_end],
                        pos[q_begin:q_end],
                        kw[q_begin:q_end, core.idx_dim :],
                        L,
                        table,
                    )
            if gen_active:
                q_fp8_gen, weights_gen = self._indexer_q_side(
                    x[tc:], pos[tc:], kw[tc:, core.idx_dim :], L, table
                )
        if ctx_active:
            self._select_ctx(
                step, k_pool, q_fp8_ctx, weights_ctx, topk_buf, ctx_q_split=ctx_q_split
            )
            if ctx_q_split is not None:
                q_begin, q_end = ctx_q_split.q_begin, ctx_q_split.q_end
                if ctx_q_split.local_split:
                    per = ctx_q_split.per
                    if tc == core.tp_size * per:
                        topk_buf[:tc].copy_(
                            allgather(topk_buf[q_begin:q_end], None, core.tp_group, core.tp_pg)
                        )
                    else:
                        local_pad = step.get("ix_qsplit_pad")
                        if local_pad is None:
                            local_pad = step["ix_qsplit_pad"] = torch.empty(
                                [per, core.idx_topk], dtype=torch.int32, device=topk_buf.device
                            )
                        local_n = q_end - q_begin
                        if local_n > 0:
                            local_pad[:local_n].copy_(topk_buf[q_begin:q_end])
                        topk_buf[:tc].copy_(
                            allgather(local_pad, None, core.tp_group, core.tp_pg)[:tc]
                        )
                else:
                    topk_buf[:tc].copy_(
                        allgather(
                            topk_buf[q_begin:q_end], ctx_q_split.q_sizes, core.tp_group, core.tp_pg
                        )
                    )
        if gen_active:
            ctx = step["num_contexts"]
            num_gens = step["num_seqs"] - ctx
            assert gen % num_gens == 0, (gen, num_gens)
            next_n = gen // num_gens
            kv_lens = step["kv_lens_cuda"][ctx : ctx + num_gens]
            col_width = effective_gen_col_width(step, ctx, num_gens, core._max_ctx_len)
            logits = cute_dsl_fp8_paged_mqa_logits(
                torch.reshape(q_fp8_gen, [num_gens, next_n, core.idx_heads, core.idx_dim]),
                k_pool,
                weights_gen,
                kv_lens,
                step["indexer_k_cache_block_offsets"][ctx : ctx + num_gens],
                step["scheduler_metadata_buffer"],
                col_width,
                use_pdl=core._use_pdl,
            )
            dsa_indexer_topk_decode(
                logits, kv_lens, topk_buf[tc:], next_n,
                step["radix_aux_indices"], step["radix_aux_logits"],
                selector=core._ix_topk_selector,
            )  # fmt: skip

    def _ix_plan(self, step, ctx_q_split: SimpleNamespace | None = None) -> list[SimpleNamespace]:
        """The step's indexer scoring plan, the same for each of its indexer layers."""
        core = self.core
        local_split = ctx_q_split is not None and ctx_q_split.local_split
        plan = []
        for block in step["indexer_blocks"]:
            b_lo = max(block.token_start, ctx_q_split.q_begin) if local_split else block.token_start
            b_hi = min(block.token_end, ctx_q_split.q_end) if local_split else block.token_end
            if b_hi <= b_lo:
                continue
            n_k = block.k_token_end - block.k_token_start
            tiles = []
            if n_k > 0:
                tile = optimal_gvr_prefill_tile(b_hi - b_lo, n_k, core.prefill_logits_budget)
                for lo in range(b_lo, b_hi, tile):
                    hi = min(lo + tile, b_hi)
                    # The windows are the block's own, indexed from its first row.
                    ks = block.cu_seqlen_ks[lo - block.token_start : hi - block.token_start]
                    ke = block.cu_seqlen_ke[lo - block.token_start : hi - block.token_start]
                    tiles.append((lo, hi, ks, ke))
            plan.append(
                SimpleNamespace(
                    token_start=b_lo,
                    token_end=b_hi,
                    k_token_start=block.k_token_start,
                    n_k=n_k,
                    tiles=tiles,
                    scheds=None,
                )
            )
        return plan

    def _select_ctx(
        self,
        step,
        k_pool,
        q_fp8,
        weights,
        topk_buf,
        *,
        ctx_q_split: SimpleNamespace | None = None,
    ) -> None:
        """Select `index_topk` positions, window-local, for each context row this rank scores."""
        core = self.core
        plan = step.get("ix_plan")
        if plan is None:
            plan = step["ix_plan"] = self._ix_plan(step, ctx_q_split)
        if self._gvr_ws is None:
            # On the first context step, which the KV-capacity estimate's profiling forward
            # is: the pool is sized with the top-k's scratch held, and every top-k launch this
            # engine's tiles reach compiles here rather than on a served step (each tile holds
            # at most the logits budget, one block at most max_seq_len keys).
            self._gvr_ws = gvr_workspace(topk_buf.device)
            t0 = time.monotonic()
            calls = gvr_warmup(
                core.idx_topk, core._max_ctx_len, core.prefill_logits_budget, topk_buf.device,
                self._gvr_ws,
            )  # fmt: skip
            logger.info(
                f"modeling_v2 Mistral Large 4 NVFP4: indexer prefill top-k compiled for this "
                f"engine's tiles ({calls} warm calls, {time.monotonic() - t0:.1f} s)"
            )
        q_offset = ctx_q_split.q_begin if ctx_q_split is not None else 0
        for block in plan:
            if block.n_k <= 0:
                # No key to select from: every slot of the block's rows is empty.
                topk_buf[block.token_start : block.token_end].fill_(-1)
                continue
            ck, cs = indexer_k_cache_gather_op(
                k_pool, step["slot_mapping_fp8_fullkv"], step["slot_mapping_scale_fullkv"],
                block.k_token_start, block.n_k, core.idx_dim,
            )  # fmt: skip
            cs = torch.reshape(cs, [-1])
            scheds = block.scheds
            if scheds is None:
                scheds = block.scheds = [
                    mqa_logits_schedule(ks, ke, block.n_k, core.idx_heads)
                    for _, _, ks, ke in block.tiles
                ]
            for (lo, hi, ks, ke), sched in zip(block.tiles, scheds):
                q_lo = lo - q_offset
                q_hi = hi - q_offset
                logits = fp8_mqa_logits(
                    q_fp8[q_lo:q_hi],
                    (ck, cs),
                    weights[q_lo:q_hi],
                    ks,
                    ke,
                    clean_logits=True,
                    schedule_meta=sched,
                )
                cute_dsl_gvr_topk_prefill(
                    logits, ks, ke, topk_buf[lo:hi], core.idx_topk, self._gvr_ws
                )
                # Freed before the next tile's is allocated: one tile is live at a time.
                del logits

    def _attn_ctx(self, step, L, fused_q, lat_out, req_idx, topk_buf, ctx):
        """Sparse MLA over the context rows into `lat_out`, on the step's path (`ctx`)."""
        core = self.core
        tc = fused_q.shape[0]
        src = L.kv_source
        flash_mla_sparse_ctx(
            fused_q,
            step["latent_pool"],
            step["latent_kv"],
            step["block_table"],
            req_idx[:tc],
            topk_buf[:tc],
            core.softmax_scale,
            lat_out,
            ctx=ctx,
            kv_source=src,
            shared_source=core.shared_source[src],
            pool_row=core._pool_row[src],
            tokens_per_block=step["tokens_per_block"],
            stride_factor=core._stride_factor,
            idx_topk=core.idx_topk,
            mla_decode=core._mla_decode,
        )

    def _mlp_parts(self, o, L):
        """Return ``(routed, shared)`` partials for a MoE layer, or ``(None, dense)`` for layer 0."""
        core = self.core
        gu = self._linear_fp8(o, L.mlp_gu, L.mlp_gu_s)
        codes, scale = silu_and_mul_fp8_quantize_1x128_packed_ue8m0(gu)
        shared = fp8_prequantized_swap_ab_gemm(
            codes, scale, L.mlp_dn, L.mlp_dn_s, torch.bfloat16, True
        )
        m = L.moe
        if m is None:
            return None, shared
        logits = cublas_mm(o, m.router, None, torch.float32)
        ids, weights = renorm_moe_routing_op(logits, core.topk, torch.bfloat16)
        # One NVFP4 quantization under the layer's static scale serves every expert's slice on
        # every rank: the width slices' partials sum.
        xq, xs = fp4_quantize(o, m.gscale, _NVFP4_SF_VEC, False, _NVFP4_SF_LINEAR)
        routed = fp4_block_scale_moe_runner(
            None, None, xq, xs.view(torch.float8_e4m3fn), m.fc1_w, m.fc1_s, None, None, None,
            None, m.fc2_w, m.fc2_s, None, m.out1, m.out1_gate, m.out2, core.num_experts,
            core.topk, None, None, core.moe_inter, core.expert_offset, core.local_experts, None,
            _MOE_ROUTING_METHOD, True, _MOE_ACT_SWIGLU, topk_weights=weights, topk_ids=ids,
            tune_max_num_tokens=core.max_num_tokens,
        )[0]  # fmt: skip
        return routed, shared

    def _mlp(self, o, L):
        """This rank's share of the layer's MLP, a partial sum: the dense SwiGLU slice on the
        dense layer; on a MoE layer every routed expert's width slice plus the shared expert's
        slice."""
        routed, shared = self._mlp_parts(o, L)
        if routed is None:
            return shared
        return torch.add(routed, shared)

    def _topk_buf(self, step, rows: int, tc: int, skip_ctx: bool, skip_gen: bool):
        """Where this step's selections land, request-local positions. A phase the engine
        skipped (every sequence within index_topk) takes the dense causal index it wrote."""
        if skip_ctx and skip_gen:
            return step["topk_indices_buffer"][:rows]
        buf = torch.empty(
            [rows, self.core.idx_topk], dtype=torch.int32, device=step["block_table"].device
        )
        if skip_ctx and tc:
            buf[:tc].copy_(step["topk_indices_buffer"][:tc])
        if skip_gen and rows > tc:
            buf[tc:].copy_(step["topk_indices_buffer"][tc:rows])
        return buf

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        lora_params: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        core = self.core
        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
        h = (
            nn.functional.embedding(input_ids, self._embed)
            if inputs_embeds is None
            else inputs_embeds
        )
        rows = h.shape[0]
        dev = h.device
        # The slot mappings and windows follow the prepared token order; a padded input
        # would scatter keys into stale slots.
        assert rows == step["num_tokens"], (rows, step["num_tokens"])
        tc = step["num_ctx_tokens"]
        gen = rows - tc
        skip_ctx = step["skip_ctx"]
        skip_gen = step["skip_gen"] if gen else True
        pos = torch.reshape(position_ids, [-1])
        req_idx = step["req_idx_per_token"][:rows]
        topk_buf = self._topk_buf(step, rows, tc, skip_ctx, skip_gen)
        ctx = self._ctx_workspace(step, tc, dev) if tc else None
        pad_heads = ctx is not None and (ctx.ws_buf is not None or core._mla_decode is None)
        fuse_vup_wo = (
            rows >= _PREFILL_VUP_FP8_MIN_ROWS
            and h.is_cuda
            and core.v_dim == 128
            and core.kv_lora % 64 == 0
        )
        scratch = self._scratch(
            rows, h.dtype, dev, pad_heads=pad_heads, alloc_attn_out=not fuse_vup_wo
        )

        x = flashinfer_rmsnorm(h, self._norm0, core.eps, use_pdl=core._use_pdl)
        residual = h
        spec_metadata = kwargs.get("spec_metadata")
        for layer_idx, L in enumerate(self._layers):
            attn_out = self._attention(
                step,
                L,
                x,
                pos,
                req_idx,
                topk_buf,
                scratch,
                ctx,
                tc,
                skip_ctx,
                skip_gen,
                run_vup=not fuse_vup_wo,
            )
            if fuse_vup_wo:
                codes, scale = v_up_fp8_quantize_dg(scratch.lat_out, L.v_b_t, use_pdl=core._use_pdl)
                partial = fp8_prequantized_swap_ab_gemm(
                    codes, scale, L.wo, L.wo_s, torch.bfloat16, True
                )
            else:
                partial = self._linear_fp8(attn_out, L.wo, L.wo_s)
            o = cute_dsl_allreduce_add_rmsnorm(
                partial, residual, L.ffn_norm, torch.empty_like(partial), core._lamport
            )
            if (
                core._sharp_ar_ws is not None
                and L.moe is not None
                and _SHARP_AR_MIN_ROWS <= rows <= core._sharp_ar_ws.max_rows
            ):
                routed, shared = self._mlp_parts(o, L)
                x = sharp_dual_allreduce_add_rmsnorm(
                    routed,
                    shared,
                    residual,
                    L.next_norm,
                    torch.empty_like(shared),
                    core._sharp_ar_ws,
                )
            else:
                mlp = self._mlp(o, L)
                x = cute_dsl_allreduce_add_rmsnorm(
                    mlp, residual, L.next_norm, torch.empty_like(mlp), core._lamport
                )
            if spec_metadata is not None:
                spec_metadata.maybe_capture_hidden_states(layer_idx, residual)
        return x

    def _scratch(
        self, rows: int, dtype, dev, *, pad_heads: bool = True, alloc_attn_out: bool = True
    ) -> SimpleNamespace:
        """Per-step scratch every layer rewrites in turn: the attention output, the absorbed
        query (padded to 64 heads with `[core.heads, 32)` zeroed when `core.heads < 32` and an
        uninitialized `[32, 64)` tail for workspace prefill, or unpadded at this rank's heads
        for direct paged-FP8 decode), the latent attention output, a NoPE owner's 576-wide
        latent rows (the rope key zero for the step), and the legacy FlashMLA scheduler slot."""
        core = self.core
        bf16 = dict(dtype=dtype, device=dev)
        fused_q = torch.empty(
            [rows, _FLASH_MLA_HEADS if pad_heads else core.heads, core.lat_dim], **bf16
        )
        if pad_heads and core.heads < _FLASH_MLA_HEAD_TILE:
            fused_q[:, core.heads : _FLASH_MLA_HEAD_TILE].zero_()
        return SimpleNamespace(
            attn_out=(
                torch.empty([rows, core.heads * core.v_dim], **bf16) if alloc_attn_out else None
            ),
            fused_q=fused_q,
            lat_out=torch.empty([rows, core.heads, core.kv_lora], **bf16),
            nope_lat=torch.zeros([rows, core.lat_dim], **bf16),
            sched=None,
        )

    def _ctx_workspace(self, step, tc: int, dev) -> SimpleNamespace:
        """The context rows' path for the step, chosen once on host ints by its context KV and
        query-row count.

        The held workspace, bf16 `[core.ctx_workspace_rows, 576]` (`_ctx_workspace_rows`), is
        allocated on the first context step when `ctx_workspace_rows > 0` so the KV-capacity
        estimate's profiling forward holds it when sizing the pool.

        The direct decode path (`ws_buf=None`) handles both small-context steps
        (`tc <= _ctx_small_decode_threshold(n_kv)`) and steps whose total context KV exceeds the
        held workspace, routing directly to unpadded paged-FP8 `cute_dsl_ds_mla_sparse_decode`
        without dequant-gather or 64-head padding.

        The workspace path (`ws_buf is not None`) gathers dequantized bf16 latent rows once per
        owner layer (`ds_mla_dequant_gather_tiled`) and runs `flash_mla_sparse_prefill`, caching
        shared-source layer 35 in `kept` whenever `2 * n_kv <= held`."""
        # Under KV reuse a context request attends over its cached prefix and its new tokens.
        n_kv = step["ctx_cached_tokens"] + step["num_ctx_tokens"]
        if self._ws_buf is None and self.core.ctx_workspace_rows > 0:
            # On the first context step: the KV-capacity estimate's profiling forward is one,
            # so the peak it measures, which sizes the pool, holds this buffer.
            self._ws_buf = torch.empty(
                [self.core.ctx_workspace_rows, self.core.lat_dim], dtype=torch.bfloat16, device=dev
            )
            logger.info(
                f"modeling_v2 Mistral Large 4 NVFP4: context workspace held, {self._ws_buf.shape[0]} "
                f"rows x {self.core.lat_dim} bf16 ({self._ws_buf.nbytes / 2**20:.0f} MiB)"
            )
        held = self._ws_buf.shape[0] if self._ws_buf is not None else 0
        has_mla_decode = getattr(self.core, "_mla_decode", None) is not None
        if n_kv > held or (has_mla_decode and tc <= _ctx_small_decode_threshold(n_kv)):
            bounds = [(lo, min(lo + _CTX_DECODE_ROWS, tc)) for lo in range(0, tc, _CTX_DECODE_ROWS)]
            logger.debug(
                f"modeling_v2 Mistral Large 4 NVFP4: context tc={tc}, n_kv={n_kv}, held={held}: "
                f"decode path, {len(bounds)} sub-batches"
            )
            sched = (
                {}
                if has_mla_decode
                else {rows: get_mla_metadata()[0] for rows in {hi - lo for lo, hi in bounds}}
            )
            return SimpleNamespace(
                ws_buf=None,
                sub_batches=bounds,
                sched=sched,
            )
        ctx = step["num_contexts"]
        cu = step["cu_ctx_kv"]
        lens = cu[1:] - cu[:-1]
        kv_req = torch.repeat_interleave(
            torch.arange(ctx, dtype=torch.int32, device=dev), lens, output_size=n_kv
        )
        kv_pos = (torch.arange(n_kv, device=dev) - cu[:-1][kv_req]).to(torch.int32)
        keep = 2 * n_kv <= held
        logger.debug(
            f"modeling_v2 Mistral Large 4 NVFP4: context KV {n_kv} of the held {held} rows: "
            f"workspace path, the shared source {'kept' if keep else 'gathered again'}"
        )
        return SimpleNamespace(
            kv_req=kv_req,
            kv_pos=kv_pos,
            ws_off=None if ctx <= 1 else cu[:-1].to(torch.int32),
            ws_buf=self._ws_buf[:n_kv],
            kept=self._ws_buf[n_kv : 2 * n_kv] if keep else None,
            ws={},
        )

    def _attention(
        self, step, L, x, pos, req_idx, topk_buf, s, ctx, tc, skip_ctx, skip_gen, *, run_vup=True
    ):
        """One layer's attention block, both phases, into `s.attn_out` (returned when `run_vup`),
        or into `s.lat_out` when the caller fuses V-up with FP8 quantization before `wo`."""
        core = self.core
        rows = x.shape[0]
        q = self._linear_fp8(x, L.wq, L.wq_s)
        q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
        fq = s.fused_q[:, : core.heads]
        # SSMax in place; its rope half (a NoPE layer's zero) into the absorbed query's tail.
        ssmax_scaling_fused_q(
            q3,
            pos,
            L.ssmax_s,
            L.ssmax_b,
            q3,
            fq[..., core.kv_lora :],
            L.rope,
            use_pdl=core._use_pdl,
        )
        if L.indexer is not None:
            self._indexer(step, x, pos, L, topk_buf, tc, skip_ctx, skip_gen)
        bmm_out(
            torch.transpose(q3[..., : L.nope], 0, 1), L.k_b,
            torch.transpose(fq[..., : core.kv_lora], 0, 1),
        )  # fmt: skip
        if L.owner:
            # Every row's latent, context and generation, before either phase reads the pool;
            # the query tail is roped in the same call.
            ds_mla_rope_append(
                self._latent(x, L, s.nope_lat), fq, pos, core._rope.indexer, req_idx,
                step["block_table"], step["latent_pool"], core._pool_row[L.index], L.rope,
            )  # fmt: skip
        if tc:
            self._attn_ctx(step, L, s.fused_q[:tc], s.lat_out[:tc], req_idx, topk_buf, ctx)
        if rows > tc:
            cute_dsl_ds_mla_sparse_decode(
                s.fused_q[tc:],
                step["latent_kv"],
                topk_buf[tc:],
                core.softmax_scale,
                s.lat_out[tc:],
                compiled=core._mla_decode,
                req_id=req_idx[tc:],
                block_table=step["block_table"],
                block_size=step["tokens_per_block"],
                stride_factor=core._stride_factor,
                layer_id=core._pool_row[L.kv_source],
            )
        if not run_vup:
            return s.lat_out
        bmm_out(
            torch.transpose(s.lat_out, 0, 1),
            L.v_b_t,
            torch.transpose(torch.reshape(s.attn_out, [rows, core.heads, core.v_dim]), 0, 1),
        )
        return s.attn_out

    def dspark_forward(
        self,
        draft,
        noise_embedding,
        query_positions,
        num_ctx_per_req,
        ctx_k_cache,
        ctx_v_cache,
        ctx_cache_batch_idx,
        ctx_kv_cache=None,
        ctx_page_table=None,
        block_placement=None,
    ):
        del ctx_k_cache, ctx_v_cache, block_placement
        return _dspark_block(
            self.core,
            draft,
            noise_embedding,
            query_positions,
            num_ctx_per_req,
            ctx_cache_batch_idx,
            ctx_kv_cache,
            ctx_page_table,
        )


class DecodeTarget:
    """Generation-only steps, including uniform DSpark verification blocks; graph captured."""

    def __init__(self, core: MistralLarge4TpModelingV2) -> None:
        """Take the per-layer views once, off the real weights. Everything an engine value
        fixes is read off `self.core` at the call."""
        self.core = core
        self._contract_pending = step_contract_enabled()
        self._layers = _layer_views(core, prepare_r128c4=True)
        self._embed = core.w["embed"]
        self._norm0 = core.w["l0_attn_norm"]
        self._shared_stream = torch.cuda.Stream()
        self._shared_fork = torch.cuda.Event()
        self._shared_join = torch.cuda.Event()
        self._latent_stream = torch.cuda.Stream()
        self._latent_fork = torch.cuda.Event()
        self._latent_join = torch.cuda.Event()
        self._keys_fork = torch.cuda.Event()
        self._keys_ready = torch.cuda.Event()
        self._wo_ar_push = _wo_ar_push_for_core(core)
        _precompile_target_gemv(core, self._layers)
        if resolved_disagg_role() == "context":
            self._moe_states, self._moe_layers = {}, {}
        else:
            self._moe_states, self._moe_layers = _build_moe_engines(
                core, self._layers, self._norm0.device
            )

    def _check_step_contract(self, md) -> None:
        """Opt-in first-forward fail-fast: calling `step_args` reads every metadata field this
        target consumes (private trtllm surface). Fixed at engine construction, so once per
        target instance, and off in a served engine."""
        if not self._contract_pending:
            return
        try:
            self.step_args(md)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def step_args(self, md: TrtllmAttentionMetadata) -> dict:
        """The common batch state. States the two context counts instead of reading them
        back: this target runs only when there are no context rows."""
        step = _step_common(md, self.core.indexer_layers)
        step.update(num_contexts=0, num_ctx_tokens=0)
        return step

    def _latent(self, x, L, nope_lat):
        """`[RMSNorm(c_kv) | k_pe]`, 576 wide: a RoPE owner's kv_a row, normalized in place; a
        NoPE owner's 512-wide latent normalized into `nope_lat`, whose rope key stays zero."""
        core = self.core
        kv = cublas_mm(x, L.wkv_a)
        if L.rope:
            c_kv = kv[:, : core.kv_lora]
            flashinfer_rmsnorm(c_kv, L.kv_norm, core.eps, out=c_kv, use_pdl=core._use_pdl)
            return kv
        flashinfer_rmsnorm(
            kv, L.kv_norm, core.eps, out=nope_lat[:, : core.kv_lora], use_pdl=core._use_pdl
        )
        return nope_lat

    def _append_latent(self, step, x, pos, req_idx, L, nope_lat):
        """Compute `[RMSNorm(c_kv) | k_pe]` and append to the fp8_ds_mla latent pool."""
        core = self.core
        if (
            x.shape[0] <= _ML4_BF16_FUSED_MAX_TOKENS
            and pos.dtype == torch.int32
            and core.kv_lora == 512
            and core.rope_dim == 64
            and core.hidden % 2048 == 0
        ):
            ml4_wkv_a_rmsnorm_rope_append(
                x,
                L.wkv_a,
                L.kv_norm,
                core.eps,
                pos,
                core._rope.indexer,
                req_idx,
                step["block_table"],
                step["latent_pool"],
                core._pool_row[L.index],
                L.rope,
                use_pdl=core._use_pdl,
            )
            return
        if (
            x.shape[0] > _FUSED_KV_NORM_ROPE_MIN_TOKENS
            and core.kv_lora == 512
            and core.rope_dim == 64
        ):
            kv = cublas_mm(x, L.wkv_a)
            fused_kv_norm_rope_append(
                kv,
                L.kv_norm,
                core.eps,
                None,
                pos,
                core._rope.indexer,
                req_idx,
                step["block_table"],
                step["latent_pool"],
                core._pool_row[L.index],
                L.rope,
            )
            return
        lat = self._latent(x, L, nope_lat)
        ds_mla_rope_append(
            lat, None, pos, core._rope.indexer, req_idx,
            step["block_table"], step["latent_pool"], core._pool_row[L.index], L.rope,
        )  # fmt: skip

    def _indexer_keys(
        self, step, x, pos, L, *, include_wp: bool = True, split_k: int | None = None
    ):
        """Project and scatter this step's indexer keys, returning `kw_w` `[rows, 32]` or None."""
        core = self.core
        ix = L.indexer
        table = core._rope.indexer if ix.rope else core._rope.identity
        k_pool = step["ix_pools"][L.index]
        if (
            x.is_cuda
            and x.shape[0] <= _ML4_BF16_FUSED_MAX_TOKENS
            and pos.dtype == torch.int32
            and core.idx_dim == 128
            and core.rope_dim == 64
            and core.hidden % 2048 == 0
        ):
            wk = ix.wk_wp if include_wp else ix.wk_wp[:, : core.idx_dim]
            return ml4_ix_wk_wp_cache_update(
                x,
                wk,
                ix.k_norm_w,
                ix.k_norm_b,
                pos,
                table,
                k_pool,
                step["slot_mapping_fp8"],
                step["slot_mapping_scale"],
                split_k=split_k,
                use_pdl=core._use_pdl,
                include_wp=include_wp,
            )
        kw = cublas_mm(x, ix.wk_wp)
        cute_dsl_indexer_k_cache_update(
            kw[:, : core.idx_dim], ix.k_norm_w, ix.k_norm_b, pos,
            table.view(-1, 2, core.rope_dim // 2), k_pool,
            step["slot_mapping_fp8"], step["slot_mapping_scale"], x.shape[0],
            is_neox=False, compiled=core._ix_k[k_pool.is_contiguous()], validate=False,
        )  # fmt: skip
        return kw[:, core.idx_dim :]

    def _indexer(
        self,
        step,
        x,
        pos,
        L,
        topk_buf,
        skip_gen: bool,
        iss=None,
        *,
        kw=_UNSET,
        keys_ready=None,
        latent_fork=None,
    ):
        """Append this step's keys to the layer's key pool; unless the engine skipped the
        indexer (every sequence within index_topk), score every sequence's paged keys and
        select `index_topk` positions per row into `topk_buf`."""
        if kw is _UNSET:
            kw = self._indexer_keys(step, x, pos, L)
        if skip_gen:
            return
        core = self.core
        ix = L.indexer
        rows = x.shape[0]
        table = core._rope.indexer if ix.rope else core._rope.identity
        q_fp8 = torch.empty(
            [rows, core.idx_heads, core.idx_dim], dtype=torch.float8_e4m3fn, device=x.device
        )
        weights = torch.empty([rows, core.idx_heads], dtype=torch.float32, device=x.device)
        ml4_ix_q_fused(
            x,
            ix.q_norm_w,
            ix.q_norm_b,
            core.idx_eps,
            ix.wq_b,
            ix.wq_b_s_r128c4,
            pos,
            ix.ssmax_s,
            ix.ssmax_b,
            table,
            core.idx_weight_scale,
            q_fp8,
            weights,
            wp=getattr(ix, "wp", None),
            kw_w=kw,
            weight_scale_dg=ix.wq_b_s,
            keys_ready=keys_ready,
            use_pdl=core._use_pdl,
        )
        num_gens = step["num_seqs"]
        next_n = rows // num_gens
        kv_lens = step["kv_lens_cuda"][:num_gens]
        if iss is not None:
            logits = cute_dsl_fp8_paged_mqa_logits(
                torch.reshape(q_fp8, [num_gens, next_n, core.idx_heads, core.idx_dim]),
                step["ix_pools"][L.index],
                weights,
                iss["shard_ctx"],
                iss["shard_block_table"],
                iss["schedule"],
                iss["capacity"],
                use_pdl=core._use_pdl,
            )
            if latent_fork is not None:
                latent_fork.record()
            cute_hist_topk(
                logits,
                kv_lens,
                topk_buf,
                core._hist_workspace,
                next_n,
                iss["l_thresh"],
            )
            return
        col_width = effective_gen_col_width(step, 0, num_gens, core._max_ctx_len)
        logits = cute_dsl_fp8_paged_mqa_logits(
            torch.reshape(q_fp8, [num_gens, next_n, core.idx_heads, core.idx_dim]),
            step["ix_pools"][L.index],
            weights,
            kv_lens,
            step["indexer_k_cache_block_offsets"][:num_gens],
            step["scheduler_metadata_buffer"],
            col_width,
            use_pdl=core._use_pdl,
        )
        if latent_fork is not None:
            latent_fork.record()
        dsa_indexer_topk_decode(
            logits, kv_lens, topk_buf, next_n,
            step["radix_aux_indices"], step["radix_aux_logits"],
            selector=core._ix_topk_selector,
        )  # fmt: skip

    def _shared_mlp(self, o, L):
        """Dense layer-0 or shared-expert SwiGLU MLP using low-M tcgen05 GEMV with DeepGEMM fallback."""
        pdl = self.core._use_pdl
        if (
            L.moe is not None
            and _FUSED_FP8_SHARED_MIN_ROWS <= o.shape[0] <= _FUSED_FP8_SHARED_MAX_ROWS
            and fused_fp8_shared_expert_low_m.is_valid(
                o, L.mlp_gu, L.mlp_gu_s, L.mlp_dn, L.mlp_dn_s
            )
        ):
            return fused_fp8_shared_expert_low_m(
                o, L.mlp_gu, L.mlp_gu_s, L.mlp_dn, L.mlp_dn_s, use_pdl=pdl
            )
        gu = ml4_mx_gemv(o, L.mlp_gu, L.mlp_gu_s_r128c4, weight_scale_dg=L.mlp_gu_s, use_pdl=pdl)
        return ml4_mx_gemv_swiglu(
            gu, L.mlp_dn, L.mlp_dn_s_r128c4, weight_scale_dg=L.mlp_dn_s, use_pdl=pdl
        )

    def _routed_and_shared_mlp(self, o, L, xq, xs):
        """Run routed NVFP4 MoE on the main stream overlapped with shared MLP on `_shared_stream`."""
        core = self.core
        m = L.moe

        def routed():
            logits = cublas_mm(o, m.router, None, torch.float32)
            return fp4_block_scale_moe_runner(
                logits, None, xq, xs, m.fc1_w, m.fc1_s, None, None, None, None, m.fc2_w, m.fc2_s,
                None, m.out1, m.out1_gate, m.out2, core.num_experts, core.topk, None, None,
                core.moe_inter, core.expert_offset, core.local_experts, None, _MOE_ROUTING_METHOD,
                True, _MOE_ACT_SWIGLU, tune_max_num_tokens=core.max_num_tokens,
            )[0]  # fmt: skip

        return _run_parallel_in_capture(
            routed,
            lambda: self._shared_mlp(o, L),
            self._shared_fork,
            self._shared_join,
            self._shared_stream,
        )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        lora_params: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        core = self.core
        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
        h = (
            nn.functional.embedding(input_ids, self._embed)
            if inputs_embeds is None
            else inputs_embeds
        )
        rows = h.shape[0]
        dev = h.device
        assert rows == step["num_tokens"] and rows % step["num_seqs"] == 0, (
            rows,
            step["num_tokens"],
            step["num_seqs"],
        )
        # A separate graph is captured for steps whose sequences all fit in index_topk, so
        # this host branch is a per-capture constant.
        skip_gen = step["skip_gen"]
        pos = torch.reshape(position_ids, [-1])
        req_idx = step["req_idx_per_token"][:rows]
        if skip_gen:
            topk_buf = step["topk_indices_buffer"][:rows]
        else:
            topk_buf = torch.empty([rows, core.idx_topk], dtype=torch.int32, device=dev)
        iss = core._prepare_iss_step(step, rows, skip_gen)
        scratch = self._scratch(rows, h.dtype, dev)

        x = flashinfer_rmsnorm(h, self._norm0, core.eps, use_pdl=core._use_pdl)
        residual = h
        spec_metadata = kwargs.get("spec_metadata")
        wo_ar = _wo_ar_for_rows(self._wo_ar_push, core.tp_size, rows)
        use_persistent_tp4 = (
            core._persistent_tp4_ws is not None
            and _PERSISTENT_TP4_MIN_ROWS <= rows <= core._persistent_tp4_ws.max_m
        )
        use_sharp_ar = (
            core._sharp_ar_ws is not None
            and _SHARP_AR_MIN_ROWS <= rows <= core._sharp_ar_ws.max_rows
        )
        for layer_idx, L in enumerate(self._layers):
            attn_out = self._attention(step, L, x, pos, req_idx, topk_buf, scratch, skip_gen, iss)
            partial = ml4_mx_gemv(
                attn_out,
                L.wo,
                L.wo_s_r128c4,
                weight_scale_dg=L.wo_s,
                ar=wo_ar,
                use_pdl=core._use_pdl,
            )
            if L.moe is None:
                o = cute_dsl_allreduce_add_rmsnorm(
                    partial,
                    residual,
                    L.ffn_norm,
                    torch.empty_like(partial),
                    core._lamport,
                    skip_publish=(wo_ar is not None),
                )
                mlp = self._shared_mlp(o, L)
                x = cute_dsl_allreduce_add_rmsnorm(
                    mlp, residual, L.next_norm, torch.empty_like(mlp), core._lamport
                )
            elif use_persistent_tp4:
                o = cute_dsl_allreduce_add_rmsnorm(
                    partial,
                    residual,
                    L.ffn_norm,
                    torch.empty_like(partial),
                    core._lamport,
                    skip_publish=(wo_ar is not None),
                )
                self._shared_fork.record()
                with torch.cuda.stream(self._shared_stream):
                    self._shared_fork.wait()
                    o.record_stream(self._shared_stream)
                    shared = self._shared_mlp(o, L)
                    self._shared_join.record()
                x = persistent_tp4_moe_op(
                    o,
                    L.moe.router_raw,
                    L.moe.gscale,
                    L.moe.fc1_w,
                    L.moe.fc1_s,
                    L.moe.fc2_w,
                    L.moe.fc2_s,
                    L.moe.out1,
                    L.moe.out1_gate,
                    L.moe.out2,
                    shared,
                    residual,
                    L.next_norm,
                    torch.empty_like(o),
                    core._persistent_tp4_ws,
                    spare_sms=8,
                    shared_ready_event=self._shared_join,
                )
            else:
                o, xq, xs = allreduce_add_rmsnorm_nvfp4(
                    partial,
                    residual,
                    L.ffn_norm,
                    L.moe.gscale,
                    core._lamport,
                    skip_publish=(wo_ar is not None),
                )
                routed, shared = self._routed_and_shared_mlp(o, L, xq, xs)
                if use_sharp_ar:
                    x = sharp_dual_allreduce_add_rmsnorm(
                        routed,
                        shared,
                        residual,
                        L.next_norm,
                        torch.empty_like(shared),
                        core._sharp_ar_ws,
                    )
                else:
                    x = allreduce_add2_rmsnorm(
                        routed,
                        shared,
                        residual,
                        L.next_norm,
                        torch.empty_like(shared),
                        core._lamport,
                    )
            if spec_metadata is not None:
                spec_metadata.maybe_capture_hidden_states(layer_idx, residual)
        return x

    def _scratch(self, rows: int, dtype, dev) -> SimpleNamespace:
        """Per-step scratch every layer rewrites in turn: the attention output, the absorbed
        query at this rank's heads (every element written by each layer: the absorption BMM
        and the SSMax op's rope tail or zeros), a NoPE owner's 576-wide latent rows (the rope
        key zero for the step), and the latent attention output the native decode writes.
        Under `gen_attn_flash_mla` the query is FlashMLA's 64 heads (this rank's first, the
        rest zero for the step), the scratch carries the FlashMLA scheduler the step's first
        layer fills and the rest share (captured with the step), and the latent output is kept
        only for the unfused glue, which copies FlashMLA's live heads into it."""
        core = self.core
        bf16 = dict(dtype=dtype, device=dev)
        return SimpleNamespace(
            attn_out=torch.empty([rows, core.heads * core.v_dim], **bf16),
            fused_q=torch.empty([rows, core.heads, core.lat_dim], **bf16),
            nope_lat=torch.zeros([rows, core.lat_dim], **bf16),
            lat_out=torch.empty([rows, core.heads, core.kv_lora], **bf16),
        )

    def _attention(self, step, L, x, pos, req_idx, topk_buf, s, skip_gen: bool, iss=None):
        """One layer's attention block into `s.attn_out` (returned) with CUDA-graph side-stream
        overlap (`_keys_fork`, `_latent_stream`) and direct-index `cute_dsl_ds_mla_sparse_decode_vup`."""
        core = self.core
        rows = x.shape[0]
        fq = s.fused_q
        side = self._latent_stream
        capturing = torch.cuda.is_current_stream_capturing()
        has_inline_wp = (
            L.indexer is not None
            and x.is_cuda
            and _ml4_ix_q_fused_serves(rows)
            and getattr(L.indexer, "wp", None) is not None
        )
        defer_latent_to_topk = (
            L.indexer is not None
            and not skip_gen
            and capturing
            and has_inline_wp
            and rows <= _ML4_BF16_FUSED_MAX_TOKENS
        )
        kw, keys_ready = _UNSET, None
        if L.indexer is not None:
            include_wp = not (skip_gen or (has_inline_wp and pos.dtype == torch.int32))
            if capturing:
                self._keys_fork.record()
                with torch.cuda.stream(side):
                    self._keys_fork.wait()
                    kw = self._indexer_keys(step, x, pos, L, include_wp=include_wp)
                    self._keys_ready.record()
                keys_ready = None if skip_gen else self._keys_ready
            else:
                kw = self._indexer_keys(step, x, pos, L, include_wp=include_wp)

        latent_on_main = L.owner and L.indexer is None and capturing
        rope_table = core._rope.indexer if L.rope else None

        def select():
            if L.indexer is not None and not skip_gen:
                self._indexer(
                    step,
                    x,
                    pos,
                    L,
                    topk_buf,
                    False,
                    iss,
                    kw=kw,
                    keys_ready=keys_ready,
                    latent_fork=self._latent_fork if defer_latent_to_topk else None,
                )
            if latent_on_main:
                self._append_latent(step, x, pos, req_idx, L, s.nope_lat)

        use_single_q_absorb = (
            rows <= _ML4_Q_ABSORB_GEMV_MAX_TOKENS
            and pos.dtype == torch.int32
            and core.kv_lora == 512
            and core.qk_dim == 128
            and core.rope_dim == 64
            and serves_q_absorb(L.wq.shape[0], L.wq.shape[1], rows)
        )
        use_fused_q_absorb = (
            not use_single_q_absorb
            and rows <= _ML4_Q_ABSORB_MAX_TOKENS
            and core.heads in _ML4_Q_ABSORB_HEADS
            and core.kv_lora == 512
            and core.qk_dim == 128
            and core.rope_dim == 64
            and (L.rope or rows > _ML4_WQ_SSMAX_MAX_TOKENS or pos.dtype != torch.int32)
        )

        def query_q():
            pdl = core._use_pdl
            if use_single_q_absorb:
                ml4_mx_gemv_q_absorb(
                    x,
                    L.wq,
                    L.wq_s_r128c4,
                    L.k_b,
                    pos,
                    L.ssmax_s,
                    L.ssmax_b,
                    fq,
                    L.rope,
                    rope_table=rope_table,
                    use_pdl=pdl,
                )
            elif use_fused_q_absorb:
                q = ml4_mx_gemv(x, L.wq, L.wq_s_r128c4, weight_scale_dg=L.wq_s, use_pdl=pdl)
                q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
                ssmax_q_absorb_rope(
                    q3,
                    L.k_b,
                    pos,
                    L.ssmax_s,
                    L.ssmax_b,
                    fq,
                    L.rope,
                    rope_table=rope_table,
                    use_pdl=pdl,
                )
            else:
                if rows <= _ML4_WQ_SSMAX_MAX_TOKENS and pos.dtype == torch.int32:
                    q = ml4_mx_gemv(
                        x,
                        L.wq,
                        L.wq_s_r128c4,
                        weight_scale_dg=L.wq_s,
                        ssmax=(
                            pos,
                            L.ssmax_s,
                            L.ssmax_b,
                            fq[..., core.kv_lora :],
                            L.rope,
                            rope_table,
                        ),
                        use_pdl=pdl,
                    )
                    q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
                else:
                    q = ml4_mx_gemv(x, L.wq, L.wq_s_r128c4, weight_scale_dg=L.wq_s, use_pdl=pdl)
                    q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
                    ssmax_scaling_fused_q(
                        q3,
                        pos,
                        L.ssmax_s,
                        L.ssmax_b,
                        q3,
                        fq[..., core.kv_lora :],
                        L.rope,
                        rope_table=rope_table,
                        use_pdl=pdl,
                    )
                bmm_out(
                    torch.transpose(q3[..., : L.nope], 0, 1), L.k_b,
                    torch.transpose(fq[..., : core.kv_lora], 0, 1),
                )  # fmt: skip

        if defer_latent_to_topk:
            select()
            with torch.cuda.stream(side):
                self._latent_fork.wait()
                query_q()
                self._latent_join.record()
            if L.owner:
                with torch.cuda.stream(self._shared_stream):
                    self._latent_fork.wait()
                    self._append_latent(step, x, pos, req_idx, L, s.nope_lat)
                    self._shared_join.record()
            self._latent_join.wait()
            if L.owner:
                self._shared_join.wait()
        else:

            def query():
                query_q()
                if L.owner and not latent_on_main:
                    self._append_latent(step, x, pos, req_idx, L, s.nope_lat)

            if (L.indexer is not None and not skip_gen) or latent_on_main:
                _run_parallel_in_capture(select, query, self._latent_fork, self._latent_join, side)
            else:
                query()
                if L.indexer is not None and capturing:
                    self._keys_ready.wait()
        cute_dsl_ds_mla_sparse_decode_vup(
            s.fused_q,
            step["latent_kv"],
            topk_buf,
            L.v_b,
            core.softmax_scale,
            torch.reshape(s.attn_out, [rows, core.heads, core.v_dim]),
            compiled=core._mla_decode,
            req_id=req_idx,
            block_table=step["block_table"],
            block_size=step["tokens_per_block"],
            stride_factor=core._stride_factor,
            layer_id=core._pool_row[L.kv_source],
            lat_out=s.lat_out,
            v_b_t=L.v_b_t,
        )
        return s.attn_out

    def dspark_forward(
        self,
        draft,
        noise_embedding,
        query_positions,
        num_ctx_per_req,
        ctx_k_cache,
        ctx_v_cache,
        ctx_cache_batch_idx,
        ctx_kv_cache=None,
        ctx_page_table=None,
        block_placement=None,
    ):
        del ctx_k_cache, ctx_v_cache, block_placement
        return _dspark_block(
            self.core,
            draft,
            noise_embedding,
            query_positions,
            num_ctx_per_req,
            ctx_cache_batch_idx,
            ctx_kv_cache,
            ctx_page_table,
        )


class DraftModel(_BaseDraftModel):
    """SM103 TP4/TP8 BF16 DSpark backbone and vocab-parallel RNN-Markov head."""

    def __init__(self, shell, draft_config, *, cublas_op=None):
        super().__init__(shell, draft_config, cublas_op=cublas_op)
        self._fused_kv_a = None
        self._fused_kv_norm = None
        self._kv_stream = None
        self._kv_fork = None
        self._kv_join = None
        self._hproj_fork = None
        self._hproj_join = None
        self._w_joint_se = None
        self._w_joint_h_t = None
        self._proj_zeros = None

    @property
    def markov_vocab_size(self) -> int:
        return self.core.w["draft_markov_embedding"].shape[0]

    @property
    def markov_output_is_sharded(self) -> bool:
        return self.core.w["draft_markov_output"].shape[0] * self.core.tp_size == (
            self.markov_vocab_size
        )

    def _ensure_kv_stream(self, device: torch.device) -> None:
        if self._kv_stream is None or self._kv_stream.device != device:
            self._kv_stream = torch.cuda.Stream(device=device)
            self._kv_fork = torch.cuda.Event()
            self._kv_join = torch.cuda.Event()
            self._hproj_fork = torch.cuda.Event()
            self._hproj_join = torch.cuda.Event()

    def _ensure_markov_joint_split(self) -> None:
        if self._w_joint_se is not None:
            return
        w = self.core.w
        if "draft_joint" in w and tuple(w["draft_joint"].shape) == (1536, 7168):
            w_joint = w["draft_joint"]
            self._w_joint_se = w_joint[:, :1024].contiguous()
            self._w_joint_h_t = w_joint[:, 1024:].contiguous().t()

    def launch_markov_h_proj(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.cuda.Event | None]:
        """Launch ``hidden_states @ W_h^T`` on ``_kv_stream`` overlapped with ``local_logits``."""
        self._ensure_markov_joint_split()
        if (
            self._w_joint_h_t is None
            or not hidden_states.is_cuda
            or hidden_states.shape[-1] != self._w_joint_h_t.shape[0]
        ):
            return None, None
        self._ensure_kv_stream(hidden_states.device)
        cur = torch.cuda.current_stream(hidden_states.device)
        self._hproj_fork.record(cur)
        with torch.cuda.stream(self._kv_stream):
            self._kv_stream.wait_event(self._hproj_fork)
            h_proj = cublas_mm(hidden_states, self._w_joint_h_t, None, None)
            self._hproj_join.record(self._kv_stream)
        if not torch.cuda.is_current_stream_capturing():
            hidden_states.record_stream(self._kv_stream)
        return h_proj, self._hproj_join

    def logits_processor(self, hidden, lm_head, attn_metadata, gather):
        if (
            gather
            and lm_head is getattr(self._shell, "lm_head", None)
            and hasattr(self._shell, "capped_logits")
        ):
            return self._shell.capped_logits(hidden, attn_metadata, _DRAFT_LOGITS_SLOT)
        logits = self._shell.logits_processor(hidden, lm_head, attn_metadata, gather)
        return tanh_softcap(logits, self._shell.softcap)

    def _build_fused_kv_buffers(self):
        if self._layers is not None:
            return
        w, core = self.core.w, self.core
        self._layers = []
        kv_a_rows = []
        kv_norms = []
        for i in range(self._num_attn_layers):
            prefix = f"l{i}_draft_"
            kv_b = w[prefix + "wkv_b"].view(core.heads, core.nope + core.v_dim, core.kv_lora)
            kv_a_rows.append(w[prefix + "wkv_a"])
            kv_norms.append(w[prefix + "kv_a_norm"])
            self._layers.append(
                SimpleNamespace(
                    attn_norm=w[prefix + "attn_norm"],
                    q=w[prefix + "wq"].t(),
                    kv_a=w[prefix + "wkv_a"].t(),
                    kv_norm=w[prefix + "kv_a_norm"],
                    k_b=kv_b[:, : core.nope].contiguous(),
                    v_b=kv_b[:, core.nope :].contiguous(),
                    out=w[prefix + "wo"].t(),
                    ffn_norm=w[prefix + "ffn_norm"],
                    gate_up=w[prefix + "w13"].t(),
                    down=w[prefix + "w2"].t(),
                    next_norm=(
                        w[f"l{i + 1}_draft_attn_norm"]
                        if i + 1 < self._num_attn_layers
                        else w["draft_final_norm"]
                    ),
                )
            )
        if kv_a_rows:
            self._fused_kv_a = torch.cat(kv_a_rows, dim=0).contiguous().t()
            self._fused_kv_norm = torch.stack(kv_norms, dim=0).contiguous()
        if "draft_target_norm" in w:
            norm_w = w["draft_target_norm"]
            self._proj_zeros = torch.zeros(
                (256, core.hidden), dtype=norm_w.dtype, device=norm_w.device
            )
        self._ensure_markov_joint_split()
        if "draft_joint" in w and w["draft_joint"].is_cuda:
            self._ensure_kv_stream(w["draft_joint"].device)

    def embed_draft_block(self, anchors, block_size):
        weight = self.core.w["embed"]
        masks = self.core.w["draft_mask"]
        if anchors.is_cuda:
            return triton_embed_draft_block(anchors, weight, masks, block_size)
        return triton_embed_draft_block.reference(anchors, weight, masks, block_size)

    def _ensure_proj_zeros(
        self, rows: int, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        if rows > 256:
            return torch.zeros((rows, self.core.hidden), dtype=dtype, device=device)
        if (
            self._proj_zeros is not None
            and self._proj_zeros.device == device
            and self._proj_zeros.dtype == dtype
        ):
            return self._proj_zeros[:rows]
        if torch.cuda.is_current_stream_capturing():
            return torch.zeros((rows, self.core.hidden), dtype=dtype, device=device)
        self._proj_zeros = torch.zeros((256, self.core.hidden), dtype=dtype, device=device)
        return self._proj_zeros[:rows]

    def project_target_hidden(self, hidden):
        w = self.core.w
        w_proj = w["draft_target_projection"]
        if hidden.is_cuda and not torch.cuda.is_current_stream_capturing():
            hidden.record_stream(torch.cuda.current_stream())
        if w_proj.shape[1] == hidden.shape[1]:
            projected = cublas_mm(hidden, w_proj.t(), None, None)
            return flashinfer_rmsnorm(
                projected, w["draft_target_norm"], self.core.eps, use_pdl=self.core._use_pdl
            )
        k_shard = w_proj.shape[1]
        k_start = self.core.tp_rank * k_shard
        hidden_shard = hidden[:, k_start : k_start + k_shard]
        partial = torch.mm(hidden_shard, w_proj.t())
        zeros = self._ensure_proj_zeros(partial.shape[0], partial.dtype, partial.device)
        out = torch.empty_like(partial)
        res_scratch = torch.empty_like(partial)
        return cute_dsl_allreduce_add_rmsnorm(
            partial,
            zeros,
            w["draft_target_norm"],
            out,
            self.core._lamport,
            residual_out=res_scratch,
        )

    def precompute_context_kv(self, projected_hidden, positions):
        self._build_fused_kv_buffers()
        self._ensure_rope()
        core = self.core
        rows = projected_hidden.shape[0]
        out = projected_hidden.new_empty((rows, len(self._layers), 1, core.lat_dim))
        positions = positions.reshape(-1)
        if self._fused_kv_a is not None and self._fused_kv_norm is not None:
            kv = cublas_mm(projected_hidden, self._fused_kv_a, None, None)
            triton_latent_tail(
                kv,
                self._fused_kv_norm,
                core.eps,
                positions,
                self._rope.indexer,
                out,
            )
        return out, None

    def vocab_parallel_markov_tokens(
        self,
        local_block: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        vp_head: SoftcapVocabParallelHead,
    ) -> torch.Tensor:
        w = self.core.w
        self._ensure_markov_joint_split()
        h_proj = vp_head.consume_last_h_proj(hidden_states)
        if h_proj is None and self._w_joint_h_t is not None and hidden_states.is_cuda:
            num_reqs, block_len, hidden_dim = hidden_states.shape
            h_proj = cublas_mm(
                hidden_states.reshape(num_reqs * block_len, hidden_dim),
                self._w_joint_h_t,
                None,
                None,
            )
        if h_proj is not None:
            h_proj = h_proj.view(hidden_states.shape[0], hidden_states.shape[1], -1)
        return vp_head.rnn_markov_tokens(
            local_block,
            first_prev_tokens,
            hidden_states,
            w["draft_markov_embedding"],
            w["draft_joint"],
            w["draft_joint_bias"],
            w["draft_markov_output"],
            linear_fn=_cublas_linear,
            gate_fn=triton_markov_gate,
            markov_joint_se=self._w_joint_se,
            h_proj=h_proj,
        )

    def vocab_parallel_markov_logits(
        self,
        local_block: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        vp_head: SoftcapVocabParallelHead,
    ) -> torch.Tensor:
        w = self.core.w
        w_out = w["draft_markov_output"]
        w_out_rows = (
            w_out
            if w_out.shape[0] == vp_head.shard_width
            else w_out[vp_head.col_base : vp_head.col_base + vp_head.shard_width]
        )
        local_biased = torch.empty(
            local_block.shape, dtype=torch.float32, device=local_block.device
        )
        rnn_markov_chain_tokens(
            local_block,
            first_prev_tokens,
            hidden_states,
            w["draft_markov_embedding"],
            w["draft_joint"],
            w["draft_joint_bias"],
            w_out_rows,
            vp_head.col_base,
            vp_head.exchange,
            softcap=vp_head.softcap,
            biased_out=local_biased,
            need_final_tokens=False,
            linear_fn=_cublas_linear,
            gate_fn=triton_markov_gate,
        )
        return tp_allgather(local_biased, self.core.model_config.mapping, dim=-1)

    def apply_markov_chain_logits(
        self,
        base_logits,
        first_prev_tokens,
        *,
        argmax_fn=None,
        vocab_slice=None,
        hidden_states,
        tp_exchange=None,
    ):
        if not base_logits.is_cuda:
            del argmax_fn, tp_exchange
            assert vocab_slice is None, vocab_slice
            return super().apply_markov_chain_logits(
                base_logits,
                first_prev_tokens,
                hidden_states=hidden_states,
            )
        w = self.core.w
        output = (
            w["draft_markov_output"]
            if vocab_slice is None
            else w["draft_markov_output"][vocab_slice]
        )
        if tp_exchange is not None:
            col_base = tp_exchange.tp_rank * base_logits.shape[-1]
            refined = torch.empty(base_logits.shape, dtype=torch.float32, device=base_logits.device)
            rnn_markov_chain_tokens(
                base_logits,
                first_prev_tokens,
                hidden_states,
                w["draft_markov_embedding"],
                w["draft_joint"],
                w["draft_joint_bias"],
                output,
                col_base,
                tp_exchange,
                softcap=None,
                biased_out=refined,
                need_final_tokens=False,
                linear_fn=_cublas_linear,
                gate_fn=triton_markov_gate,
            )
            return refined
        previous = first_prev_tokens.long()
        state = None
        refined = []
        for i in range(base_logits.shape[1]):
            emb_w = w["draft_markov_embedding"]
            valid = (previous >= 0) & (previous < emb_w.shape[0])
            emb = nn.functional.embedding(previous.clamp(0, emb_w.shape[0] - 1), emb_w)
            emb = emb.masked_fill(~valid.unsqueeze(-1), 0)
            if state is None:
                state = torch.zeros_like(emb)
            joint = cublas_mm(
                torch.cat((state, emb, hidden_states[:, i]), dim=-1),
                w["draft_joint"].t(),
                w["draft_joint_bias"],
                None,
            )
            state, emitted = triton_markov_gate(joint, state)
            bias = cublas_mm(emitted, output.t(), None, None)
            logits = base_logits[:, i] + bias
            refined.append(logits)
            previous = logits.argmax(dim=-1) if argmax_fn is None else argmax_fn(logits)
        return torch.stack(refined, dim=1)


class LowMDecodeTarget:
    """Dedicated low-row decode Target using persistent ``ml4_moe_engine``."""

    def __init__(self, core: MistralLarge4TpModelingV2, decode: DecodeTarget) -> None:
        self.core = core
        self._decode = decode
        lamport = getattr(core, "_lamport", None)
        self._ar_push = (
            ar_push_desc_from_lamport(lamport)
            if (
                core.tp_size in (4, 8, 16)
                and lamport is not None
                and getattr(lamport, "fused_skip_publish_moe", None) is not None
            )
            else None
        )
        if core.moe_inter == _ML4_MOE_TP16_INTER:
            self._ar_push_rows = _ML4_MOE_AR_PUSH_ROWS_TP16
        elif core.moe_inter == _ML4_MOE_TP4_INTER:
            self._ar_push_rows = frozenset(range(1, _ML4_MOE_ENGINE_MAX_TOKENS_TP4 + 1))
        else:
            self._ar_push_rows = frozenset(range(1, _ML4_MOE_ENGINE_MAX_TOKENS + 1))

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        lora_params: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        del lora_params
        core = self.core
        decode = self._decode
        decode._check_step_contract(attn_metadata)
        step = decode.step_args(attn_metadata)
        h = (
            nn.functional.embedding(input_ids, decode._embed)
            if inputs_embeds is None
            else inputs_embeds
        )
        rows = h.shape[0]
        dev = h.device
        assert rows == step["num_tokens"] and rows % step["num_seqs"] == 0, (
            rows,
            step["num_tokens"],
            step["num_seqs"],
        )
        skip_gen = step["skip_gen"]
        pos = torch.reshape(position_ids, [-1])
        req_idx = step["req_idx_per_token"][:rows]
        if skip_gen:
            topk_buf = step["topk_indices_buffer"][:rows]
        else:
            topk_buf = torch.empty([rows, core.idx_topk], dtype=torch.int32, device=dev)
        iss = core._prepare_iss_step(step, rows, skip_gen)
        scratch = decode._scratch(rows, h.dtype, dev)
        moe_handles = decode._moe_layers[rows]

        x = flashinfer_rmsnorm(h, decode._norm0, core.eps, use_pdl=core._use_pdl)
        residual = h
        spec_metadata = kwargs.get("spec_metadata")
        wo_ar = _wo_ar_for_rows(decode._wo_ar_push, core.tp_size, rows)
        ar_push = self._ar_push if rows in self._ar_push_rows else None
        for layer_idx, L in enumerate(decode._layers):
            attn_out = decode._attention(step, L, x, pos, req_idx, topk_buf, scratch, skip_gen, iss)
            partial = ml4_mx_gemv(
                attn_out,
                L.wo,
                L.wo_s_r128c4,
                weight_scale_dg=L.wo_s,
                ar=wo_ar,
                use_pdl=core._use_pdl,
            )
            o = cute_dsl_allreduce_add_rmsnorm(
                partial,
                residual,
                L.ffn_norm,
                torch.empty_like(partial),
                core._lamport,
                skip_publish=(wo_ar is not None),
            )
            if L.moe is None:
                mlp = decode._shared_mlp(o, L)
                x = cute_dsl_allreduce_add_rmsnorm(
                    mlp, residual, L.next_norm, torch.empty_like(mlp), core._lamport
                )
            else:
                mlp = ml4_moe_engine(o, moe_handles[L.index], arp=ar_push)
                x = cute_dsl_allreduce_add_rmsnorm(
                    mlp,
                    residual,
                    L.next_norm,
                    torch.empty_like(mlp),
                    core._lamport,
                    skip_publish=(ar_push is not None),
                    read_self_from_peer=(ar_push is not None),
                )
            if spec_metadata is not None:
                spec_metadata.maybe_capture_hidden_states(layer_idx, residual)
        return x

    def dspark_forward(
        self,
        draft,
        noise_embedding,
        query_positions,
        num_ctx_per_req,
        ctx_k_cache,
        ctx_v_cache,
        ctx_cache_batch_idx,
        ctx_kv_cache=None,
        ctx_page_table=None,
        block_placement=None,
    ):
        return self._decode.dspark_forward(
            draft,
            noise_embedding,
            query_positions,
            num_ctx_per_req,
            ctx_k_cache,
            ctx_v_cache,
            ctx_cache_batch_idx,
            ctx_kv_cache=ctx_kv_cache,
            ctx_page_table=ctx_page_table,
            block_placement=block_placement,
        )


class ModelingV2MistralLarge4Nvfp4Sm103Tp(
    DecoderModelForCausalLM[MistralLarge4TpModelingV2, PretrainedConfig]
):
    # The engine builds this owner-only fp8_ds_mla latent pool in place of the DSA V2 manager
    # it resolves for the checkpoint's sparse attention config.
    runtime_hooks = RuntimeHooks(kv_cache_manager_cls=MistralLarge4CacheManager)

    @classmethod
    def check_deployment(
        cls,
        model_config: ModelConfig,
        llm_args: Optional[TorchLlmArgs],
        compute_capability: Tuple[int, int],
    ) -> None:
        _check_deployment(
            "mistral_large_4_nvfp4__sm_103__tp", model_config, llm_args, compute_capability
        )

    def __init__(self, model_config: ModelConfig):
        cfg = model_config.pretrained_config
        super().__init__(
            MistralLarge4TpModelingV2(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        self.softcap = float(cfg.softmax_tanh_gating)
        self.runtime_hooks = build_tp_runtime_hooks(
            model_config.mapping, use_cuda_graph=model_config.use_cuda_graph, perf_hooks=True
        )
        self.copy_plan = build_ml4_copy_plan(
            use_cuda_graph=model_config.use_cuda_graph,
            max_batch_size=model_config.max_batch_size,
            max_draft_len=(
                getattr(model_config.spec_config, "max_draft_len", 0)
                if model_config.spec_config is not None
                else 0
            ),
        )
        self._vision: Optional[VisionTower] = None
        vis = getattr(cfg, "vision_config", None)
        self._image_token_ids = (
            torch.tensor([vis.image_token_id], dtype=torch.int32) if vis is not None else None
        )

        self.spec_config = model_config.spec_config
        self.draft_model = None
        self.draft_config = None
        self.spec_worker = None
        self._logits_gather = None
        if self.spec_config is not None:
            # This is allocation geometry for the independently paged BF16
            # draft, not a second registry-resolved model or target cache.
            draft_cfg = PretrainedConfig(
                num_hidden_layers=int(self.spec_config._draft_model_config["n_layers"]),
                hidden_size=cfg.hidden_size,
                num_attention_heads=cfg.num_attention_heads,
                num_key_value_heads=1,
                kv_lora_rank=cfg.kv_lora_rank,
                qk_rope_head_dim=cfg.qk_rope_head_dim,
                qk_nope_head_dim=cfg.qk_nope_head_dim,
                v_head_dim=cfg.v_head_dim,
                intermediate_size=cfg.intermediate_size,
                vocab_size=cfg.vocab_size,
                max_position_embeddings=cfg.max_position_embeddings,
                sliding_window=int(
                    self.spec_config._draft_model_config["ragged_attention"].split(",")[0]
                ),
                torch_dtype=torch.bfloat16,
            )
            self.draft_config = replace(
                model_config,
                pretrained_config=draft_cfg,
                quant_config=QuantConfig(),
                quant_config_dict=None,
                sparse_attention_config=None,
                spec_config=None,
                modeling_v2_target=None,
            )
            self.draft_model = DraftModel(self, self.draft_config, cublas_op=cublas_mm)
            self.spec_worker = MistralLarge4DSparkWorker(
                self.spec_config,
                model_config.mapping,
                use_separate_draft_kv_cache=True,
            )
            self.spec_worker.set_target_model(self)
            self.spec_worker.set_draft_model(self.draft_model)
            self.epilogue.append(self.spec_worker)

    def set_guided_decoder(self, guided_decoder: CapturableGuidedDecoder) -> bool:
        if self.spec_worker is None:
            return False
        return self.spec_worker.set_guided_decoder(guided_decoder)

    @property
    def multimodal_token_ids(self) -> Optional[torch.Tensor]:
        return self._image_token_ids

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        return_context_logits: bool = False,
        spec_metadata=None,
        lora_params: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Soft-cap target logits before verification and return the worker result."""
        worker_input_ids = input_ids
        multimodal_params = kwargs.get("multimodal_params") or []
        if multimodal_params:
            rows = _image_rows(self._vision, multimodal_params)
            if rows is not None:
                inputs_embeds = _splice_image_rows(
                    self.model.w["embed"], input_ids, rows, kwargs.get("mm_token_indices")
                )
                input_ids = None
        if self.spec_worker is None:
            logits = super().forward(
                attn_metadata,
                cast(torch.IntTensor, input_ids),
                position_ids,
                inputs_embeds,
                return_context_logits,
                spec_metadata,
                lora_params,
                **kwargs,
            )
            return tanh_softcap(logits, self.softcap)
        hidden = self.model(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            spec_metadata=spec_metadata,
            lora_params=lora_params,
            **kwargs,
        )
        gathered_hidden = nn.functional.embedding(spec_metadata.gather_ids, hidden)
        vp_head = getattr(self.spec_worker, "target_vocab_parallel_head", None)
        if isinstance(vp_head, SoftcapVocabParallelHead):
            logits = vp_head.shard_logits(gathered_hidden)
        else:
            logits = ModelingV2MistralLarge4Nvfp4Sm103Tp.capped_logits(
                self, gathered_hidden, attn_metadata, _TARGET_LOGITS_SLOT
            )
        return self.spec_worker(
            input_ids=worker_input_ids,
            position_ids=position_ids,
            hidden_states=hidden,
            logits=logits,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=self.draft_model,
            resource_manager=kwargs.get("resource_manager"),
        )

    def _gather_capped_local_logits(
        self, local: torch.Tensor, slot: int = _TARGET_LOGITS_SLOT
    ) -> torch.Tensor:
        gather = getattr(self, "_logits_gather", None)
        if gather is not None and local.shape[0] <= gather.rows:
            return symm_logits_gather_softcap(local, gather, slot, self.softcap)
        logits = tp_allgather(local, self.model_config.mapping, dim=-1).float()
        return tanh_softcap(logits, self.softcap)

    def capped_logits(self, hidden: torch.Tensor, attn_metadata, slot: int) -> torch.Tensor:
        gather = getattr(self, "_logits_gather", None)
        if gather is None or hidden.shape[0] > gather.rows:
            logits = self.logits_processor(hidden, self.lm_head, attn_metadata, True)
            return tanh_softcap(logits, self.softcap)
        local = self.lm_head.apply_linear(hidden, self.lm_head.bias)
        return self._gather_capped_local_logits(local, slot)

    def load_weights(self, weights, *args, **kwargs):
        _weights.MODEL_WEIGHTS.load(self, weights)

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        _weights.MODEL_WEIGHTS.load_checkpoint(self, checkpoint_dir)

    def post_load_weights(self):
        super().post_load_weights()
        self.model.post_load_weights()
        if step_contract_enabled():
            logger.info(
                "modeling_v2 loaded target=%s class=%s rank=%d world=%d vision=%s",
                __name__.rsplit(".", 1)[0],
                type(self).__name__,
                self.model_config.mapping.rank,
                self.model_config.mapping.world_size,
                getattr(self.config, "vision_config", None) is not None,
            )
        if getattr(self.config, "vision_config", None) is not None:
            self._vision = VisionTower(self.model)
        if self.draft_model is not None:
            self.draft_model._build_fused_kv_buffers()
        if self.spec_worker is not None:
            mapping = self.model_config.mapping
            lm_head = self.lm_head
            if (
                str(getattr(lm_head.tp_mode, "value", lm_head.tp_mode)).lower() != "column"
                or not lm_head.gather_output
                or lm_head.padding_size != 0
                or lm_head.weight.dtype != torch.bfloat16
            ):
                raise ValueError(
                    f"Mistral Large 4 TP lm_head must be unpadded bf16 column-parallel gathered; "
                    f"got tp_mode={lm_head.tp_mode!r}, gather_output={lm_head.gather_output}, "
                    f"padding_size={lm_head.padding_size}, dtype={lm_head.weight.dtype}"
                )
            lm_head_out_dtype = getattr(lm_head, "output_dtype", None) or lm_head.weight.dtype
            if mapping.tp_size <= 8 and lm_head_out_dtype == torch.bfloat16:
                self._logits_gather = build_logits_gather(
                    _LOGITS_GATHER_ROWS,
                    self.lm_head.weight.shape[0],
                    mapping.tp_rank,
                    mapping.tp_size,
                )
            else:
                self._logits_gather = None
            if callable(getattr(self.spec_worker, "post_load_weights", None)):
                self.spec_worker.post_load_weights()
