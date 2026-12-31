# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: mistral-large-4-nvfp4 / sm_103 / dep, native text and image inference.

72 layers, hidden 6144, 64 query heads, MLA without q-LoRA and DeepSeek Sparse Attention
(44 full indexer layers, top-2048). Attention is data parallel over 4, 8, or 16 ranks; routed
experts (128 total, NVFP4 W4A4, top-4 softmax renormalized) are expert parallel (32/rank
at dep4, 16/rank at dep8, 8/rank at dep16). FP8 linears run via DeepGEMM
(`fp8_prequantized_swap_ab_gemm`) with dynamic 1x128 UE8M0 quantization
(`fp8_quantize_1x128_packed_ue8m0`, fused `silu_and_mul_fp8_quantize`, fused
`layer_norm_fp8_block_scale_linear`, and fused `mla_v_up_fp8_block_scale_linear`).

Context path:
- DeepGEMM FP8 MQA prefill scorer (`fp8_mqa_logits`) with per-step split-KV schedule
  (`mqa_logits_schedule`), 256 MiB logits budget, and GVR prefill top-k
  (`cute_dsl_gvr_topk_prefill`);
- `flashinfer_fused_add_rmsnorm` for attention/dense residual + RMSNorm and fused
  residual + RMSNorm inside `moe_combine`;
- Small-delta paged-FP8 decode bypass above 64K KV (skipping workspace allocation when all
  groups bypass), tiled latent dequant gather (`ds_mla_dequant_gather_tiled`) into a bounded
  context workspace up to 2**20 rows with layer-35 NoPE sharer reuse, request grouping with
  `convert_req_index_to_workspace`, per-group zero-copy V-up, and freeing attention scratch
  before MoE.

Decode path:
- Fused residual-add + RMSNorm + FP8/NVFP4 quantization (`fused_add_rmsnorm_fp8_quantize` on
  dense layer 0, `fused_add_rmsnorm_fp8_fp4_quantize` on MoE layers,
  `fused_add_rmsnorm_bf16_fp8_quantize` / `lamport_moe_combine_sparse(..., emit_fp8=True)`
  feeding next-layer `wq`) with an automatic unfused fallback outside supported bounds;
- Low-M (`rows <= _DEP_BF16_FUSED_MAX_ROWS`) single-launch SM103 BF16 Tensor-Core GEMV+append
  for resident `wkv_a` (`ml4_wkv_a_rmsnorm_rope_append`) and indexer keys
  (`ml4_ix_wk_wp_cache_update`), falling back cleanly to unfused cuBLAS + Triton/CuTe kernels
  above `_DEP_BF16_FUSED_MAX_ROWS` or on sparse-offloaded arena layers;
- In-place strided `cute_dsl_indexer_k_cache_update`, `dsa_indexer_topk_decode` (cluster
  radix for DSpark verification, radix for single-token, native fallback),
  `flash_mla_sparse_decode(..., topk_length=...)`, and `moe_finalize`;
- Side-stream overlap of indexer keys, query/latent path, and pre-quantized shared expert;
- Op-level MoE communication dispatch (`moe_dispatch` / `moe_combine`) over load-fixed workspaces:
  one-shot `lamport_moe_{dispatch,combine}`, MNNVL `a2a_moe_{dispatch,combine}`, or NCCL
  `allgather_list` / per-tensor `allgather` + `reducescatter`.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional, Tuple, cast

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm import deep_gemm as _deep_gemm
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import step_contract_enabled
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (
    flashinfer_silu_and_mul,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
    fp4_block_scale_moe_runner,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark.worker import (
    MistralLarge4DSparkWorker,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.activation.tanh_softcap import (
    tanh_softcap,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.convert_req_index_to_global import (  # noqa: E501
    convert_req_index_to_global,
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
    ds_mla_rope_append_arena,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.dsa_indexer_topk_decode import (  # noqa: E501
    build_decode_topk_selector,
    dsa_indexer_topk_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fast_attention_helpers import (  # noqa: E501
    effective_gen_col_width,
    optimal_gvr_prefill_tile,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_decode import (  # noqa: E501
    flash_mla_sparse_decode,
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
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_scaling_fused_q import (
    ssmax_scaling_fused_q,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.sparse_layout import (
    resolved_disagg_role,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark.draft_ops import (
    triton_draft_attention,
    triton_embed_draft_block,
    triton_latent_tail,
    triton_markov_gate,
    triton_markov_input,
    triton_markov_logits,
    triton_query_rope_tail,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (  # noqa: E501
    decode_jit_warmup_scope,
    fp8_prequantized_swap_ab_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.renorm_moe_routing_op import (
    renorm_moe_routing_op,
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
    _FLASH_MLA_HEADS,
    _LATENT_LAYOUT,
    _MOE_ACT_SWIGLU,
    _MOE_ROUTING_METHOD,
    _NVFP4_SF_LINEAR,
    _NVFP4_SF_VEC,
    _ctx_host_offsets,
    _ctx_kv_offsets,
    _moe_scalars,
    _most_ctx_kv,
    _prefill_blocks,
    _rope_tables,
)
from ..common import _prefill_logits_budget as _shared_prefill_logits_budget
from ..common import _step_common as _shared_step_common
from ..deployment import check_deployment as _check_deployment
from ..draft import DraftModel as _BaseDraftModel
from ..ops.attention.ssmax_q_absorb_rope import ssmax_q_absorb_rope
from ..ops.gemm.ml4_bf16_fused_gemv import BF16_FUSED_MAX_TOKENS as _DEP_BF16_FUSED_BASE_MAX_ROWS
from ..ops.gemm.ml4_bf16_fused_gemv import BF16_FUSED_WIDE_MAX_TOKENS as _DEP_BF16_FUSED_MAX_ROWS
from ..ops.gemm.ml4_bf16_fused_gemv import (
    ml4_ix_wk_wp_cache_update,
    ml4_wkv_a_rmsnorm_rope_append,
    precompile_ix_wk_wp,
    precompile_wkv_a_append,
)
from ..ops.quantization.fp8_dg_prologues import v_up_fp8_quantize_into
from ..runtime_hooks import build_dep_runtime_hooks, build_ml4_copy_plan
from ..vision import VisionTower, _image_rows, _splice_image_rows
from . import weights as _weights
from .ops.activation.silu_and_mul_fp8_quantize import silu_and_mul_fp8_quantize
from .ops.activation.triton_widen_softcap import triton_widen_softcap
from .ops.attention.flash_mla_sparse_ctx import flash_mla_sparse_ctx
from .ops.comm._moe_workspace import _has_a2a, get_a2a, use_one_shot
from .ops.comm.a2a_moe_combine import a2a_moe_combine
from .ops.comm.lamport_moe_combine import lamport_moe_combine_sparse
from .ops.comm.moe_combine import moe_combine, moe_combine_epilogue
from .ops.comm.moe_dispatch import build_moe_comm_handle, moe_combine_payload, moe_dispatch
from .ops.gemm.layer_norm_fp8_block_scale_linear import layer_norm_fp8_block_scale_linear
from .ops.gemm.mla_v_up_fp8_block_scale_linear import mla_v_up_fp8_block_scale_linear
from .ops.moe.moe_finalize import moe_finalize
from .ops.moe.sm103_ultra_moe import Sm103UltraMoeExecutor, sm103_ultra_moe
from .ops.norm.fused_add_rmsnorm_quantize import (
    fused_add_rmsnorm_bf16_fp8_quantize,
    fused_add_rmsnorm_fp8_fp4_quantize,
    fused_add_rmsnorm_fp8_quantize,
)
from .sparse_decode import SparseDecode, SparseDecodeStep

# fp8_mqa_logits allocates a `[q_rows, kv_rows]` fp32 score matrix per call; the context
# queries are tiled to keep it under the engine's budget (`_prefill_logits_budget`). Context
# steps are not captured.
# capacity: fixed: the budget's ceiling (256 MiB): 64 rows at 1048576 keys. The engine's first
# context step leaves one tile's block cached, device memory held once up beside the KV pool: a
# 1 GiB tile (1 << 28) left a dep4 rank under the 2%-of-device free-memory margin at 0.9 of free
# memory to KV at max_seq_len 1048576.
_PREFILL_LOGITS_CEILING = 1 << 26
# DSpark verification (next_n=4) rows and columns served by cluster_radix_topk_decode.
_TOPK_VERIFY_COLUMNS = (20480, 1048584)
_TOPK_VERIFY_ROWS = tuple(range(4, 257, 4))
# capacity: fixed: by attention-DP world size, the most gathered tokens one router / routing /
# NVFP4-quantize / expert call takes, the token column those entries are certified to at that
# world's expert window. At 4 ranks (32 local experts) the gathered set is up to
# 4 x max_num_tokens = 131072 rows, one call per MoE layer. At 8 or 16 ranks (16 or 8 local
# experts) larger gathered sets run in calls of 32768: the call bounds the runner's workspace,
# whose FC2 rows at 32768 tokens and top-4 stay below 2^31 bytes. A larger gathered set runs in
# chunks of this many rows, whose boundaries depend on the gathered row count alone, the same on
# every rank. A world size not listed here is refused.
_EXPERT_CALL_TOKENS = {4: 131072, 8: 32768, 16: 32768}
# capacity: fixed: by attention-DP world size, the calls of an engine under chunked prefill,
# whose steps attend a cached prefix up to max_seq_len and hold the large context workspace:
# 32768 at all worlds, a token column the expert path's entries are certified to at each world's
# expert window. A call's workspace grows with its rows: at 4 ranks one call over all 131072
# gathered rows leaves the engine about 5.6 GiB less free memory once up, more than max_seq_len
# 1048576's margin spares; so the 131072 rows run in four calls. The chunks give one call's bits
# (test_modeling_v2_routed_experts.py).
_EXPERT_CALL_TOKENS_CHUNKED = {4: 32768, 8: 32768, 16: 32768}
# Max gathered tokens per SM103a 2-CTA Ultra MoE call on eager disaggregated context workers.
_ULTRA_EXPERT_CALL_TOKENS = {4: 131072, 8: 65536, 16: 131072}
_ULTRA_EXPERT_CALL_TOKENS_CHUNKED = {4: 65536, 8: 65536, 16: 131072}
# Max per-rank rows routed to single-round Lamport before switching to MNNVL A2A.
# W=16 covers full DEP16 mbs=64 DSpark decode (256 rows <= _LAMPORT_TILE_ROWS[16]=512), keeping
# MNNVL A2A unallocated on decode-only workers and preserving fused sparse combine.
_ONE_SHOT_ROWS = {4: 1024, 8: 256, 16: 256}
# Lamport symmetric ring tile rows per rank (decoupled from broadcast crossover for W>=8 tiled steps).
_LAMPORT_TILE_ROWS = {4: 1024, 8: 1024, 16: 512}
# World sizes using tiled Lamport with load-time MNNVL alltoall fallback.
_A2A_WORLDS = (4, 8, 16)
# Upper decode token counts using fused ssmax_q_absorb_rope on H=64 decode steps (RoPE vs NoPE).
_SSMAX_ABSORB_MAX_ROWS = 128
_SSMAX_ABSORB_NOPE_MAX_ROWS = 96
# Minimum sequence batch size where FlashMLA s_q=next_n beats s_q=1 on SM103 H=64 decode.
_FLASH_MLA_SQ_MIN_SEQS = 20
# Minimum token rows in DecodeTarget for fused add+RMSNorm+FP8/NVFP4 prologue/epilogue kernels:
# live LHR b2195be5/e9649b02 proved M<=64 regresses vs overlapped C++ norm+quant while M>=72 wins.
_DECODE_FUSED_QUANT_MIN_ROWS = 65
# Zero-record_stream event-synced side-stream shared-MLP overlap window in PrefillTarget._moe.
_PREFILL_OVERLAP_MIN_ROWS = 2049
_PREFILL_OVERLAP_MAX_ROWS = 16384
# Max per-rank token count for skip_empty Triton moe_finalize on A2A PrefillTarget._moe steps.
_PREFILL_SKIP_EMPTY_MAX_ROWS = 8192
# SM split for disjoint CUDA Green Contexts overlapping shared_mlp and a2a_moe_combine on GB300.
_PREFILL_GREEN_SHARED_SMS = 120
_PREFILL_GREEN_MIN_COMM_SMS = 16
# Minimum max_num_tokens to enable context-only SM103a 2-CTA Ultra NVFP4 MoE on eager DEP workers.
_SM103_ULTRA_MOE_MIN_MAX_TOKENS = 4096
# Upper context workspace ceiling (1.125 GiB): holds one 1M-context request whole.
_CTX_WORKSPACE_MAX_ROWS = 1 << 20
# 64-head DEP small-delta crossover: above 128K KV, paged-FP8 decode beats dequant-gather + prefill.
_CTX_SMALL_DECODE_MIN_KV = 1 << 17
_CTX_SMALL_DECODE_MAX_ROWS = 1024
_CTX_SMALL_DECODE_KV_PER_ROW = 320


def _prefill_logits_budget(max_num_tokens: int, max_seq_len: int) -> int:
    return _shared_prefill_logits_budget(max_num_tokens, max_seq_len, _PREFILL_LOGITS_CEILING)


def _ctx_workspace_rows(md) -> int:
    """Context workspace rows: up to max_seq_len clamped to [2**19, 2**20]."""
    ceiling = min(max(md.max_seq_len, _CTX_WORKSPACE_ROWS), _CTX_WORKSPACE_MAX_ROWS)
    return min(_most_ctx_kv(md), ceiling)


def _small_ctx_decode_threshold(n_kv: int) -> int:
    """Query-row crossover below which 64-head paged-FP8 decode beats workspace prefill."""
    if n_kv <= _CTX_SMALL_DECODE_MIN_KV:
        return 0
    return min(
        _CTX_SMALL_DECODE_MAX_ROWS,
        (n_kv - _CTX_SMALL_DECODE_MIN_KV) // _CTX_SMALL_DECODE_KV_PER_ROW,
    )


def _step_common(md: TrtllmAttentionMetadata, indexer_layers: list[int]) -> dict:
    return _shared_step_common(md, indexer_layers, include_all_rank_num_tokens=True)


def _selection_lengths(kv_lens: torch.Tensor, next_n: int, topk: int) -> torch.Tensor:
    """Per-row valid selection count for FlashMLA's ``topk_length``."""
    offsets = torch.arange(1 - next_n, 1, dtype=torch.int32, device=kv_lens.device)
    return torch.clamp(kv_lens.unsqueeze(1) + offsets, 0, topk).view(-1)


def _rank_counts(core: "MistralLarge4DepModelingV2", step: dict, rows: int) -> tuple[int, ...]:
    counts = step["all_rank_num_tokens"]
    assert len(counts) == len(core.dp_group) and counts[core.dp_rank] == rows, (
        f"rank {core.dp_rank} holds {rows} rows; all_rank_num_tokens is {counts}"
    )
    return tuple(counts)


def _own_routing(core: "MistralLarge4DepModelingV2", m, o: torch.Tensor) -> tuple:
    logits = cublas_mm(o, m.router, None, torch.float32)
    return renorm_moe_routing_op(logits, core.topk, torch.bfloat16)


def _own_codes(m, o: torch.Tensor) -> tuple:
    return fp4_quantize(o, m.gscale, _NVFP4_SF_VEC, False, _NVFP4_SF_LINEAR)


def _own_expert_inputs(core: "MistralLarge4DepModelingV2", m, o: torch.Tensor) -> tuple:
    ids, weights = _own_routing(core, m, o)
    codes, scales = _own_codes(m, o)
    return codes, scales, ids, weights


def _routed_experts_permuted(
    core: "MistralLarge4DepModelingV2", m, gathered
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run this rank's NVFP4 expert window with ``do_finalize=False`` for fused sparse combine."""
    g_codes, g_scales, g_ids, g_weights = gathered
    permuted, _, idx = fp4_block_scale_moe_runner(
        None, None, g_codes, g_scales.view(torch.float8_e4m3fn),
        m.fc1_w, m.fc1_s, None, None, None, None, m.fc2_w, m.fc2_s, None,
        m.out1, m.out1_gate, m.out2, core.num_experts, core.topk, None, None,
        core.moe_inter, core.expert_offset, core.local_experts, None,
        _MOE_ROUTING_METHOD, False, _MOE_ACT_SWIGLU,
        topk_weights=g_weights, topk_ids=g_ids,
        tune_max_num_tokens=core.expert_tune_tokens,
        output=None,
    )  # fmt: skip
    return permuted, idx, g_weights


def _use_sm103_ultra_ctx_moe(model_config: ModelConfig, *, disagg_role: str | None = None) -> bool:
    """True on eager SM103 DEP disaggregated context workers where 2-CTA SM103a Ultra NVFP4 MoE
    replaces trtllmGen Sm100f cubins with zero decode/CUDA-graph impact."""
    if (
        disagg_role != "context"
        or bool(getattr(model_config, "use_cuda_graph", False))
        or int(getattr(model_config, "max_num_tokens", 0) or 0) < _SM103_ULTRA_MOE_MIN_MAX_TOKENS
    ):
        return False
    cfg = model_config.pretrained_config
    mapping = model_config.mapping
    local_experts = cfg.n_routed_experts // mapping.moe_ep_size
    return (
        cfg.hidden_size % 256 == 0
        and cfg.moe_intermediate_size % 256 == 0
        and 1 <= local_experts <= 32
    )


def _routed_experts_ultra(
    core: "MistralLarge4DepModelingV2",
    m,
    gathered,
    out=None,
    finalize: bool = False,
    *,
    skip_empty: bool = False,
) -> torch.Tensor:
    """Run this rank's NVFP4 expert window through the SM103a 2-CTA Ultra MoE OpWrapper."""
    del finalize, skip_empty
    codes, scales, ids, weights = gathered
    assert core._sm103_moe is not None
    return sm103_ultra_moe(
        core._sm103_moe,
        codes,
        scales,
        ids,
        weights,
        m.fc1_w,
        m.fc1_s,
        m.fc2_w,
        m.fc2_s,
        m.out1_gate,
        m.gscale2,
        m.out2,
        out=out,
        call_tokens=core.expert_call_tokens,
    )


def _routed_experts_fp4(
    core: "MistralLarge4DepModelingV2",
    m,
    gathered,
    out=None,
    finalize: bool = False,
    *,
    skip_empty: bool = False,
) -> torch.Tensor:
    """Run this rank's NVFP4 expert window via fp4_block_scale_moe_runner in bounded chunks."""
    codes, scales, ids, weights = gathered
    total = codes.shape[0]
    sf_row = scales.numel() // total
    call = core.expert_call_tokens
    routed_all = out
    if out is None and (total > call or finalize):
        routed_all = codes.new_empty((total, core.hidden), dtype=torch.bfloat16)
    for lo in range(0, total, call):
        hi = min(lo + call, total)
        part = fp4_block_scale_moe_runner(
            None, None, codes[lo:hi], scales[lo * sf_row : hi * sf_row].view(torch.float8_e4m3fn),
            m.fc1_w, m.fc1_s, None, None, None, None, m.fc2_w, m.fc2_s, None, m.out1, m.out1_gate,
            m.out2, core.num_experts, core.topk, None, None, core.moe_inter, core.expert_offset,
            core.local_experts, None, _MOE_ROUTING_METHOD, not finalize, _MOE_ACT_SWIGLU,
            topk_weights=weights[lo:hi], topk_ids=ids[lo:hi],
            tune_max_num_tokens=core.expert_tune_tokens,
            output=None if out is None or finalize else out[lo:hi],
        )  # fmt: skip
        if finalize:
            permuted, _, idx = part
            moe_finalize(
                permuted,
                idx,
                weights[lo:hi],
                routed_all[lo:hi],
                skip_empty=skip_empty,
                use_pdl=core._use_pdl,
            )
            del permuted, idx
            continue
        part = part[0]
        if out is not None:
            continue
        if routed_all is None:
            routed_all = part
        else:
            routed_all[lo:hi].copy_(part)
    return routed_all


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


def _check_fused_wkv_static(core: "MistralLarge4DepModelingV2", wkv_a, kv_norm, rope: bool) -> bool:
    """Validate load-time weight/layout invariants for ml4_wkv_a_rmsnorm_rope_append once."""
    hidden = getattr(core, "hidden", 0)
    if (
        wkv_a is None
        or kv_norm is None
        or core.kv_lora != 512
        or core.rope_dim != 64
        or hidden <= 0
        or hidden % 2048 != 0
    ):
        return False
    w_rm = wkv_a.t()
    expected_n = 576 if rope else 512
    rope_table = core._rope.indexer
    return (
        w_rm.is_cuda
        and w_rm.dtype == torch.bfloat16
        and w_rm.is_contiguous()
        and w_rm.data_ptr() % 16 == 0
        and tuple(w_rm.shape) == (expected_n, hidden)
        and kv_norm.is_cuda
        and kv_norm.dtype == torch.bfloat16
        and kv_norm.is_contiguous()
        and tuple(kv_norm.shape) == (512,)
        and rope_table is not None
        and rope_table.is_cuda
        and rope_table.dtype == torch.float32
        and rope_table.is_contiguous()
    )


def _check_fused_ix_static(core: "MistralLarge4DepModelingV2", ix) -> bool:
    """Validate load-time weight/layout invariants for ml4_ix_wk_wp_cache_update once."""
    hidden = getattr(core, "hidden", 0)
    if (
        ix is None
        or core.idx_dim != 128
        or core.rope_dim != 64
        or hidden <= 0
        or hidden % 2048 != 0
        or ix.wk_wp is None
        or ix.k_norm_w is None
        or ix.k_norm_b is None
    ):
        return False
    w_rm = ix.wk_wp.t()
    table = core._rope.indexer if ix.rope else core._rope.identity
    return (
        table is not None
        and table.is_cuda
        and table.dtype == torch.float32
        and table.is_contiguous()
        and w_rm.is_cuda
        and w_rm.dtype == torch.bfloat16
        and w_rm.is_contiguous()
        and w_rm.data_ptr() % 16 == 0
        and tuple(w_rm.shape) == (160, hidden)
        and ix.k_norm_w.is_cuda
        and ix.k_norm_w.dtype == torch.float32
        and ix.k_norm_w.is_contiguous()
        and tuple(ix.k_norm_w.shape) == (128,)
        and ix.k_norm_b.is_cuda
        and ix.k_norm_b.dtype == torch.float32
        and ix.k_norm_b.is_contiguous()
        and tuple(ix.k_norm_b.shape) == (128,)
    )


def _check_fused_quant_weight(weight: torch.Tensor, hidden: int) -> bool:
    """Validate load-time RMSNorm weight invariants for fused add+RMSNorm+quantize once."""
    return (
        hidden > 0
        and hidden % 128 == 0
        and weight.is_cuda
        and weight.dim() == 1
        and weight.shape[0] == hidden
        and weight.dtype == torch.bfloat16
        and weight.stride(0) == 1
    )


def _check_fused_fp4_gscale(gscale: torch.Tensor) -> bool:
    """Validate load-time NVFP4 global scale invariants for fused add+RMSNorm+FP8+FP4 once."""
    return gscale.is_cuda and gscale.dtype == torch.float32 and gscale.numel() == 1


def _layer_views(core: "MistralLarge4DepModelingV2") -> list[SimpleNamespace]:
    """Every layer's operands with DeepGEMM MN-major packed int32 UE8M0 FP8 weight scales."""
    w = core.w
    heads, v_dim, kv_lora = core.heads, core.v_dim, core.kv_lora
    layers = []
    for i in range(core.num_layers):
        p = f"l{i}_"
        nope = core.qk_dim if core.nope_layer[i] else core.nope
        kvb = w[p + "wkv_b"]
        hn = heads * nope
        owner = core.kv_source[i] == i
        ix = None
        if core.full_indexer[i]:
            ix = SimpleNamespace(
                q_norm_w=w[p + "ix_q_norm_w"],
                q_norm_b=w[p + "ix_q_norm_b"],
                wq_b=w[p + "ix_wq_b"],
                wq_b_s=w[p + "ix_wq_b_s"].t(),
                wk_wp=w[p + "ix_wk_wp"].t(),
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
                fc1_w=w[p + "fc1_w"],
                fc1_s=w[p + "fc1_s"],
                fc2_w=w[p + "fc2_w"],
                fc2_s=w[p + "fc2_s"],
                gscale2=(1.0 / w[p + "isc2"]).contiguous(),
                **vars(_moe_scalars(w[p + "isc1"], w[p + "isc2"], w[p + "ws2_13"], w[p + "ws2_2"])),
            )
        wkv_a = w[p + "wkv_a"].t() if owner else None
        kv_norm = w[p + "kv_a_norm"] if owner else None
        ffn_norm = w[p + "ffn_norm"]
        next_norm = w[f"l{i + 1}_attn_norm"] if i + 1 < core.num_layers else w["final_norm"]
        rope = not core.nope_layer[i]
        can_ffn_quant = _check_fused_quant_weight(ffn_norm, core.hidden)
        layers.append(
            SimpleNamespace(
                index=i,
                rope=rope,
                nope=nope,
                owner=owner,
                kv_source=core.kv_source[i],
                attn_norm=w[p + "attn_norm"],
                wq=w[p + "wq"],
                wq_s=w[p + "wq_s"].t(),
                ssmax_s=w[p + "ssmax_s"],
                ssmax_b=w[p + "ssmax_b"],
                wkv_a=wkv_a,
                kv_norm=kv_norm,
                k_b=kvb[:hn].reshape(heads, nope, kv_lora),
                v_b_t=torch.transpose(kvb[hn:].reshape(heads, v_dim, kv_lora), 1, 2),
                wo=w[p + "wo"],
                wo_s=w[p + "wo_s"].t(),
                ffn_norm=ffn_norm,
                mlp_gu=w[p + "mlp_gu"],
                mlp_gu_s=w[p + "mlp_gu_s"].t(),
                mlp_dn=w[p + "mlp_dn"],
                mlp_dn_s=w[p + "mlp_dn_s"].t(),
                indexer=ix,
                moe=moe,
                next_norm=next_norm,
                can_fused_wkv_append=_check_fused_wkv_static(core, wkv_a, kv_norm, rope),
                can_fused_ix_keys=_check_fused_ix_static(core, ix),
                can_fused_ffn_quant=can_ffn_quant,
                can_fused_next_quant=_check_fused_quant_weight(next_norm, core.hidden),
                can_fused_ffn_fp4_quant=(
                    can_ffn_quant and moe is not None and _check_fused_fp4_gscale(moe.gscale)
                ),
            )
        )
    return layers


class MistralLarge4DepModelingV2(DecoderModel):
    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        self.dp_group = list(mapping.tp_group)
        self.dp_rank = mapping.tp_rank
        self._use_pdl = get_env_enable_pdl()

        self.num_layers = cfg.num_hidden_layers
        self.hidden = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        self.heads = cfg.num_attention_heads
        self.nope = cfg.qk_nope_head_dim
        self.rope_dim = cfg.qk_rope_head_dim
        self.qk_dim = self.nope + self.rope_dim
        self.v_dim = cfg.v_head_dim
        self.kv_lora = cfg.kv_lora_rank
        self.lat_dim = self.kv_lora + self.rope_dim
        self.softmax_scale = self.qk_dim**-0.5

        self.nope_layer = [bool(f) for f in cfg.nope_layer_flags]
        self.indexer_nope = [bool(f) for f in cfg.indexer_nope_layer_flags]
        self.kv_source = [int(s) for s in cfg.kv_source_layers]
        self.shared_source = [
            any(s == i and j != i for j, s in enumerate(self.kv_source))
            for i in range(self.num_layers)
        ]
        self.full_indexer = [role == "full" for role in cfg.index_sharing]
        self.indexer_layers = [i for i in range(self.num_layers) if self.full_indexer[i]]

        self.idx_heads = cfg.index_n_heads
        self.idx_dim = cfg.index_head_dim
        self.idx_topk = cfg.index_topk
        self.idx_eps = cfg.indexer_norm_eps
        self.idx_weight_scale = self.idx_dim**-0.5 * self.idx_heads**-0.5

        self.dense_layers = cfg.first_k_dense_replace
        self.num_experts = cfg.n_routed_experts
        self.topk = cfg.num_experts_per_tok
        self.moe_inter = cfg.moe_intermediate_size
        self.local_experts = self.num_experts // mapping.moe_ep_size
        self.expert_offset = self.local_experts * mapping.moe_ep_rank
        self.rope_rows = model_config.max_seq_len or cfg.max_position_embeddings
        self._use_sm103_ultra_moe = _use_sm103_ultra_ctx_moe(
            model_config, disagg_role=resolved_disagg_role()
        )
        self._sm103_moe: Sm103UltraMoeExecutor | None = None

        self.w = _weights.MODEL_WEIGHTS.declare(_weights.MODEL_WEIGHTS.dims(self))

        self._rope: SimpleNamespace | None = None
        self._derived_for = None
        self._ix_k = None
        self._ix_k_checked = False
        self._pool_row: list[int] = []
        self._sparse_decode: SparseDecode | None = None
        self._stride_factor = 0
        self._max_ctx_len = 0
        self.prefill_logits_budget = 0
        self.ctx_workspace_rows = 0
        self.expert_call_tokens = 0
        self.expert_tune_tokens = 0
        self._ix_topk_selector = None
        self._gvr_ws: torch.Tensor | None = None
        self._side_stream: torch.cuda.Stream | None = None
        self.dp_pg = None
        self.moe_comm = None
        self._prefill = self._decode = None

    def initialize_dummy_state(self, low: float, high: float, seed: int) -> None:
        """Fill packed UE8M0 FP8 weight scales (`int32`) skipped by `initialize_dummy_weights`."""
        for param in self.w.values():
            if param.dtype == torch.int32:
                param.data.fill_(0x7F7F7F7F)

    def post_load_weights(self) -> None:
        """Build kernels, side stream, MoE communication handle, and Targets once at load."""
        if self._prefill is not None:
            return
        dev = torch.cuda.current_device()
        self.build_kernels(dev)
        self._side_stream = torch.cuda.Stream(device=dev)
        mapping = self.model_config.mapping
        self.dp_pg = mapping.tp_group_pg.boxed() if mpi_disabled() else None
        one_shot_rows = _ONE_SHOT_ROWS.get(len(mapping.tp_group), 1024)
        lamport_rows = _LAMPORT_TILE_ROWS.get(len(mapping.tp_group), one_shot_rows)
        max_num_tokens = int(self.model_config.max_num_tokens or 0)
        if max_num_tokens > 0:
            one_shot_rows = min(one_shot_rows, max_num_tokens)
        self.moe_comm = build_moe_comm_handle(
            mapping,
            self.hidden,
            self.num_experts,
            self.topk,
            self.model_config.max_num_tokens,
            one_shot_rows,
            _A2A_WORLDS,
            self.dp_pg,
            lamport_max_rows=lamport_rows,
            use_pdl=self._use_pdl,
        )
        if self._use_sm103_ultra_moe:
            t0 = time.monotonic()
            self._sm103_moe = Sm103UltraMoeExecutor(
                num_experts=self.num_experts,
                top_k=self.topk,
                local_experts=self.local_experts,
                expert_offset=self.expert_offset,
            )
            self._sm103_moe.warmup(torch.device("cuda", dev), self.hidden, self.moe_inter)
            logger.info(
                "modeling_v2 Mistral Large 4 NVFP4: SM103a 2-CTA Ultra MoE compiled "
                f"(local_experts={self.local_experts}, offset={self.expert_offset}, "
                f"{time.monotonic() - t0:.1f} s)"
            )
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)

    def build_kernels(self, dev: int) -> None:
        """Build rank-local RoPE tables and strided indexer K-cache update ahead of capture."""
        self._rope = _rope_tables(
            self.model_config.pretrained_config,
            self.w["lerope_alpha"],
            self.rope_rows,
            self.w["final_norm"].dtype,
            self.w["final_norm"].device,
            identity_rows=1,
        )
        if self._ix_k is None:
            self._ix_k = {
                contiguous: build_ix_k_cache(
                    dev, is_neox=False, cache_contiguous=contiguous, use_pdl=self._use_pdl
                )
                for contiguous in (False, True)
            }
        if (
            self.w["final_norm"].is_cuda
            and self.indexer_layers
            and self.idx_dim == 128
            and self.rope_dim == 64
            and self.hidden % 2048 == 0
        ):
            dev_t = torch.device("cuda", dev)
            for max_tokens in (_DEP_BF16_FUSED_BASE_MAX_ROWS, _DEP_BF16_FUSED_MAX_ROWS):
                precompile_ix_wk_wp(
                    self.hidden,
                    dev_t,
                    pos_dtype=torch.int32,
                    use_pdl=self._use_pdl,
                    include_wp=True,
                    max_tokens=max_tokens,
                )

    def _derive_first_step(self, md) -> None:
        """Derive engine-owned KV pool geometry and max_seq_len-dependent selectors once."""
        # MV2-EXCEPTION(modelcore): max_seq_len and KV cache manager layout are finalized by the
        # engine on the first eager step; fixed once here and never re-derived on subsequent steps.
        if md.kv_cache_manager is self._derived_for:
            return
        dev = torch.cuda.current_device()
        mgr = md.kv_cache_manager
        # MV2-EXCEPTION(routing): the runtime KV cache manager instance is built after routing;
        # decline an incompatible pool layout explicitly here with the reason.
        if getattr(mgr, "latent_layout", None) != _LATENT_LAYOUT:
            raise RuntimeError(
                f"this target attends over an {_LATENT_LAYOUT} latent pool with owner-only "
                f"pages (MistralLarge4CacheManager); the engine built {type(mgr).__name__} "
                f"with layout {getattr(mgr, 'latent_layout', None)!r}. Use KV cache manager V2 "
                "and kv_cache_config.dtype auto, fp8 or fp8_ds_mla."
            )
        if list(mgr.kv_source_layers) != self.kv_source:
            raise RuntimeError("the KV cache manager's kv_source_layers differ from the config's")
        required_rope_rows = max(md.max_seq_len, int(getattr(mgr, "max_seq_len", 0) or 0))
        if required_rope_rows > self._rope.rows:
            self.rope_rows = required_rope_rows
            self._rope = _rope_tables(
                self.model_config.pretrained_config,
                self.w["lerope_alpha"],
                self.rope_rows,
                self.w["final_norm"].dtype,
                self.w["final_norm"].device,
                identity_rows=1,
            )
        if self._rope.rows < int(getattr(mgr, "max_seq_len", 0) or 0):
            raise RuntimeError(
                f"RoPE table rows ({self._rope.rows}) must cover manager max_seq_len "
                f"({mgr.max_seq_len})"
            )
        layout = mgr.sparse_layout
        if layout is not None and mgr.indexer_k_cache_local_layer_mask != self.full_indexer:
            raise ValueError("ML4 sparse selection groups differ from the model indexers")
        self._sparse_decode = SparseDecode(mgr) if layout is not None else None
        self._pool_row = [
            -1 if layout is not None and i in layout.offloaded else mgr.latent_pool_row(i)
            for i in range(self.num_layers)
        ]
        owners = mgr.kv_owner_layers if layout is None else layout.resident
        self._stride_factor = len(owners) * md.tokens_per_block
        self._max_ctx_len = md.max_seq_len
        self.prefill_logits_budget = _prefill_logits_budget(md.max_num_tokens, md.max_seq_len)
        sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
        self.ctx_workspace_rows = _ctx_workspace_rows(md)
        if self._sm103_moe is not None:
            calls = (
                _ULTRA_EXPERT_CALL_TOKENS_CHUNKED
                if md.runtime_features.chunked_prefill
                else _ULTRA_EXPERT_CALL_TOKENS
            )
        else:
            calls = (
                _EXPERT_CALL_TOKENS_CHUNKED
                if md.runtime_features.chunked_prefill
                else _EXPERT_CALL_TOKENS
            )
        self.expert_call_tokens = calls[len(self.dp_group)]
        self.expert_tune_tokens = min(
            self.expert_call_tokens, len(self.dp_group) * md.max_num_tokens
        )
        logger.info(
            f"modeling_v2 Mistral Large 4 NVFP4: sized from the engine: prefill logits budget "
            f"{self.prefill_logits_budget}, context workspace {self.ctx_workspace_rows} rows, "
            f"expert calls of {self.expert_call_tokens} rows"
        )
        if self._gvr_ws is None:
            self._gvr_ws = gvr_workspace(torch.device("cuda", dev))
        self._ix_topk_selector = build_decode_topk_selector(
            dev,
            self._max_ctx_len,
            self.idx_topk,
            sm_count=sm_count,
            use_pdl=self._use_pdl,
            verify_columns=_TOPK_VERIFY_COLUMNS,
            verify_rows=_TOPK_VERIFY_ROWS,
            gvr_workspace=self._gvr_ws,
        )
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
            and any(r >= 0 for r in self._pool_row)
        ):
            dev_t = torch.device("cuda", dev)
            for max_tokens in (_DEP_BF16_FUSED_BASE_MAX_ROWS, _DEP_BF16_FUSED_MAX_ROWS):
                precompile_wkv_a_append(
                    self.hidden,
                    dev_t,
                    tpb=md.tokens_per_block,
                    pos_dtype=torch.int32,
                    use_pdl=self._use_pdl,
                    max_tokens=max_tokens,
                )
        self._derived_for = md.kv_cache_manager

    def _select_target(self, attn_metadata) -> "PrefillTarget | DecodeTarget":
        if self._sparse_decode is not None and attn_metadata.num_contexts:
            raise NotImplementedError("ML4 sparse offload cannot run a context or mixed step")
        return self._decode if attn_metadata.num_contexts == 0 else self._prefill

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        lora_params: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        self._derive_first_step(attn_metadata)
        logger.debug(
            f"modeling_v2 Mistral Large 4 NVFP4 attention-DP rank {self.dp_rank}: "
            f"all_rank_num_tokens {attn_metadata.all_rank_num_tokens}, "
            f"num_contexts {attn_metadata.num_contexts}"
        )
        return self._select_target(attn_metadata).forward(
            attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            lora_params=lora_params,
            **kwargs,
        )


def _capped_logits(shell, hidden: torch.Tensor) -> torch.Tensor:
    """Soft-capped fp32 full-vocabulary logits in one pass."""
    return triton_widen_softcap(shell.lm_head(hidden), shell.softcap, use_pdl=shell.model._use_pdl)


def _dspark_block(
    core: MistralLarge4DepModelingV2,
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
            residual = residual + cublas_mm(values.reshape(rows, -1), layer.out, None, None)
            o = flashinfer_rmsnorm(residual, layer.ffn_norm, core.eps)
            if hasattr(layer, "w13"):
                activated = flashinfer_silu_and_mul(cublas_mm(o, layer.w13, None, None))
            else:
                gate = cublas_mm(o, layer.gate, None, None)
                up = cublas_mm(o, layer.up, None, None)
                activated = flashinfer_silu_and_mul(torch.cat((gate, up), dim=-1))
            residual = residual + cublas_mm(activated, layer.down, None, None)
            x = flashinfer_rmsnorm(residual, layer.next_norm, core.eps)
        return x
    # Zero-clone residual path on CUDA: every DSpark runtime caller
    # (`MistralLarge4DSparkWorker._prepare_paged_latent_gen_inputs` via
    # `triton_embed_draft_block` and `DFlashWorker.prepare_1st_drafter_inputs` via
    # `dflash_noise_block_embedding`) allocates a fresh per-step `noise_embedding` and
    # never reads it again after `_draft_block_forward` (and during CUDA-graph replay,
    # `triton_embed_draft_block` writes fresh embeddings before `_dspark_block` runs).
    # Consuming `noise_embedding.reshape(rows, hidden)` directly as the mutable residual
    # buffer eliminates the upfront `.clone()` launch on CUDA while the CPU path above
    # retains `.clone()` for host unit tests (`test_native_dspark.py`).
    residual = noise_embedding.reshape(rows, hidden)
    x = flashinfer_rmsnorm(residual, draft._layers[0].attn_norm, core.eps, use_pdl=core._use_pdl)
    flat_positions = query_positions.reshape(rows)
    block_kv = torch.empty(
        batch, block, core.lat_dim, dtype=noise_embedding.dtype, device=noise_embedding.device
    )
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
                block_kv,
            )

        _run_parallel_in_capture(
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
        o, residual = flashinfer_fused_add_rmsnorm(
            partial, residual, layer.ffn_norm, core.eps, use_pdl=core._use_pdl
        )
        activated = flashinfer_silu_and_mul(cublas_mm(o, layer.w13, None, None))
        mlp = cublas_mm(activated, layer.down, None, None)
        x, residual = flashinfer_fused_add_rmsnorm(
            mlp, residual, layer.next_norm, core.eps, use_pdl=core._use_pdl
        )
    return x


def _build_green_streams(
    device: int, shared_sms: int
) -> (
    tuple[torch.cuda.ExternalStream, torch.cuda.ExternalStream, int, list[tuple[object, object]]]
    | None
):
    """Split device SMs into disjoint Green Context streams for shared MLP and A2A combine."""
    if not hasattr(_deep_gemm, "set_num_sms") or not hasattr(_deep_gemm, "get_num_sms"):
        return None
    total_sms = torch.cuda.get_device_properties(device).multi_processor_count
    if total_sms < shared_sms + _PREFILL_GREEN_MIN_COMM_SMS:
        return None
    try:
        from cuda.bindings import driver as drv

        def _ck(res, what: str):
            err = res[0] if isinstance(res, tuple) else res
            if int(err) != 0:
                raise RuntimeError(f"{what} failed: {err}")
            return res[1] if len(res) == 2 else res[1:]

        dev = _ck(drv.cuDeviceGet(device), "cuDeviceGet")
        full = _ck(
            drv.cuDeviceGetDevResource(dev, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM),
            "cuDeviceGetDevResource",
        )
        res_list, _groups, rem = _ck(
            drv.cuDevSmResourceSplitByCount(1, full, 0, shared_sms),
            "cuDevSmResourceSplitByCount",
        )
        r_shared, r_comm = res_list[0], rem
        actual_shared = int(r_shared.sm.smCount)
        actual_comm = int(r_comm.sm.smCount)
        if actual_shared < 2 or actual_comm < _PREFILL_GREEN_MIN_COMM_SMS:
            return None
        handles: list[tuple[object, object]] = []
        streams: list[torch.cuda.ExternalStream] = []
        for r in (r_shared, r_comm):
            desc = _ck(drv.cuDevResourceGenerateDesc([r], 1), "cuDevResourceGenerateDesc")
            gctx = _ck(
                drv.cuGreenCtxCreate(
                    desc, dev, drv.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM
                ),
                "cuGreenCtxCreate",
            )
            cstream = _ck(
                drv.cuGreenCtxStreamCreate(gctx, drv.CUstream_flags.CU_STREAM_NON_BLOCKING, 0),
                "cuGreenCtxStreamCreate",
            )
            handles.append((gctx, cstream))
            streams.append(torch.cuda.ExternalStream(int(cstream), device=f"cuda:{device}"))
        return streams[0], streams[1], actual_shared, handles
    except (ImportError, RuntimeError, OSError) as exc:
        logger.warning(
            f"modeling_v2 Mistral Large 4 NVFP4: Green Context SM split unavailable ({exc}); "
            "falling back to standard _comm_stream"
        )
        return None


class PrefillTarget:
    """Context-bearing steps (and mixed steps with generation rows behind context rows)."""

    _routed_experts_fn = staticmethod(_routed_experts_fp4)
    _allow_sparse_moe: bool = True

    def __init__(self, core: MistralLarge4DepModelingV2) -> None:
        self.core = core
        self._routed_experts_fn = (
            _routed_experts_ultra if core._sm103_moe is not None else _routed_experts_fp4
        )
        self._allow_sparse_moe = core._sm103_moe is None
        self._contract_pending = step_contract_enabled()
        self._layers = _layer_views(core)
        self._embed = core.w["embed"]
        self._norm0 = core.w["l0_attn_norm"]
        self._ws_profiled = False
        self._gvr_prefill_warmed = False
        self._moe_fork = torch.cuda.Event()
        self._moe_join = torch.cuda.Event()
        self._shared_join = torch.cuda.Event()
        self._moe_done = torch.cuda.Event()
        self._shared_green_stream: torch.cuda.ExternalStream | None = None
        self._shared_green_sms = 0
        self._green_handles: list[tuple[object, object]] = []
        self._comm_stream: torch.cuda.Stream | None = None
        if torch.cuda.is_available():
            dev = torch.cuda.current_device()
            green = _build_green_streams(dev, _PREFILL_GREEN_SHARED_SMS)
            if green is not None:
                (
                    self._shared_green_stream,
                    self._comm_stream,
                    self._shared_green_sms,
                    self._green_handles,
                ) = green
            else:
                self._comm_stream = torch.cuda.Stream(device=dev, priority=-1)

    def _check_step_contract(self, md) -> None:
        if not self._contract_pending:
            return
        try:
            self.step_args(md)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def step_args(self, md: TrtllmAttentionMetadata) -> dict:
        step = _step_common(md, self.core.indexer_layers)
        ctx = md.num_contexts
        assert md.indexer_prefill_q_split is None, (
            f"the indexer's prefill queries are split across ranks "
            f"({md.indexer_prefill_q_split}); this target selects every context row itself"
        )
        step.update(
            num_contexts=ctx,
            num_ctx_tokens=md.num_ctx_tokens,
            seq_lens=md.seq_lens,
            skip_ctx=bool(md.skip_indexer_for_ctx_reqs),
            cu_seqlen_ks=md.cu_seqlen_ks,
            cu_seqlen_ke=md.cu_seqlen_ke,
            indexer_prefill_chunks=md.indexer_prefill_chunks,
            num_ctx_kv_tokens=md.num_ctx_kv_tokens,
            slot_mapping_fp8_fullkv=md.slot_mapping_fp8_fullkv,
            slot_mapping_scale_fullkv=md.slot_mapping_scale_fullkv,
            **_ctx_kv_offsets(md, ctx),
            **_ctx_host_offsets(md, ctx),
        )
        return step

    def _linear_fp8(self, x, w, w_s):
        codes, scale = fp8_quantize_1x128_packed_ue8m0(x)
        return fp8_prequantized_swap_ab_gemm(codes, scale, w, w_s, torch.bfloat16, True)

    def _latent(self, x, L, nope_lat):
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

    def _indexer(self, step, x, pos, L, topk_buf, tc: int, skip_ctx: bool, skip_gen: bool):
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
            validate=not core._ix_k_checked,
        )  # fmt: skip
        core._ix_k_checked = True
        if skip_ctx and skip_gen:
            return
        q = layer_norm_fp8_block_scale_linear(
            x, ix.q_norm_w, ix.q_norm_b, core.idx_eps, ix.wq_b, ix.wq_b_s, use_pdl=core._use_pdl
        )
        q = torch.reshape(q, [rows, core.idx_heads, -1])
        q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
        weights = torch.empty([rows, core.idx_heads], dtype=torch.float32, device=x.device)
        q_fp8, weights = ssmax_indexer_q_side_fused(
            q, pos, ix.ssmax_s, ix.ssmax_b, table, kw[:, core.idx_dim :],
            core.idx_weight_scale, q_fp8, weights, use_pdl=core._use_pdl,
        )  # fmt: skip
        del kw, q
        if tc and not skip_ctx:
            self._select_ctx(step, k_pool, q_fp8, weights, topk_buf, tc)
        gen = rows - tc
        if gen and not skip_gen:
            ctx = step["num_contexts"]
            num_gens = step["num_seqs"] - ctx
            assert gen % num_gens == 0, (gen, num_gens)
            next_n = gen // num_gens
            kv_lens = step["kv_lens_cuda"][ctx : ctx + num_gens]
            col_width = effective_gen_col_width(step, ctx, num_gens, core._max_ctx_len)
            logits = cute_dsl_fp8_paged_mqa_logits(
                torch.reshape(q_fp8[tc:], [num_gens, next_n, core.idx_heads, core.idx_dim]),
                k_pool,
                weights[tc:],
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

    def _ix_plan(self, step, tc: int, heads: int) -> list[SimpleNamespace]:
        core = self.core
        chunks = step["indexer_prefill_chunks"]
        if chunks is None:
            chunks = [
                SimpleNamespace(
                    token_start=0,
                    token_end=tc,
                    k_token_start=0,
                    k_token_end=step["num_ctx_kv_tokens"],
                    cu_seqlen_ks=step["cu_seqlen_ks"][:tc],
                    cu_seqlen_ke=step["cu_seqlen_ke"][:tc],
                )
            ]
        plan = []
        for chunk in chunks:
            blocks = _prefill_blocks(
                chunk, step["host_cu_ctx_new"], step["host_cu_ctx_kv"], core._max_ctx_len
            )
            for token_start, token_end, k_token_start, n_k in blocks:
                if token_end <= token_start:
                    continue
                tiles = []
                if n_k > 0:
                    shift = k_token_start - chunk.k_token_start
                    tile = optimal_gvr_prefill_tile(
                        token_end - token_start, n_k, core.prefill_logits_budget
                    )
                    for lo in range(token_start, token_end, tile):
                        hi = min(lo + tile, token_end)
                        ks = chunk.cu_seqlen_ks[lo - chunk.token_start : hi - chunk.token_start]
                        ke = chunk.cu_seqlen_ke[lo - chunk.token_start : hi - chunk.token_start]
                        if shift:
                            ks, ke = torch.sub(ks, shift), torch.sub(ke, shift)
                        tiles.append((lo, hi, ks, ke, mqa_logits_schedule(ks, ke, n_k, heads)))
                plan.append(
                    SimpleNamespace(
                        token_start=token_start,
                        token_end=token_end,
                        k_token_start=k_token_start,
                        n_k=n_k,
                        tiles=tiles,
                    )
                )
        return plan

    def _select_ctx(self, step, k_pool, q_fp8, weights, topk_buf, tc: int) -> None:
        core = self.core
        plan = step.get("ix_plan")
        if plan is None:
            plan = step["ix_plan"] = self._ix_plan(step, tc, q_fp8.shape[1])
        if core._gvr_ws is None:
            core._gvr_ws = gvr_workspace(q_fp8.device)
        if not self._gvr_prefill_warmed:
            # MV2-EXCEPTION(modelcore): GVR prefill workspace and tile launchers depend on
            # max_seq_len and prefill_logits_budget derived on the first context step; warmed once.
            t0 = time.monotonic()
            calls = gvr_warmup(
                core.idx_topk, core._max_ctx_len, core.prefill_logits_budget, q_fp8.device,
                core._gvr_ws,
            )  # fmt: skip
            self._gvr_prefill_warmed = True
            logger.info(
                f"modeling_v2 Mistral Large 4 NVFP4: indexer prefill top-k compiled for this "
                f"engine's tiles ({calls} warm calls, {time.monotonic() - t0:.1f} s)"
            )
        for block in plan:
            if block.n_k <= 0:
                topk_buf[block.token_start : block.token_end].fill_(-1)
                continue
            ck, cs = indexer_k_cache_gather_op(
                k_pool, step["slot_mapping_fp8_fullkv"], step["slot_mapping_scale_fullkv"],
                block.k_token_start, block.n_k, core.idx_dim,
            )  # fmt: skip
            cs = torch.reshape(cs, [-1])
            for lo, hi, ks, ke, schedule in block.tiles:
                logits = fp8_mqa_logits(
                    q_fp8[lo:hi],
                    (ck, cs),
                    weights[lo:hi],
                    ks,
                    ke,
                    clean_logits=False,
                    schedule_meta=schedule,
                )
                cute_dsl_gvr_topk_prefill(
                    logits, ks, ke, topk_buf[lo:hi], core.idx_topk, core._gvr_ws
                )
                del logits

    def _attn_ctx(
        self, step, L, fused_q, codes, scale_buf, req_idx, topk_buf, ctx, ws_rows, has_gen: bool
    ):
        core = self.core
        selects = L.indexer is not None and not step["skip_ctx"]
        shared = getattr(core, "shared_source", None)
        keep_ws = bool(
            getattr(ctx, "can_keep_shared", False) and shared is not None and shared[L.kv_source]
        )
        last_group = len(ctx.groups) - 1
        for idx, g in enumerate(ctx.groups):
            q0, q1 = g.rows
            lat = flash_mla_sparse_ctx(
                fused_q[q0:q1],
                step["latent_pool"],
                step["latent_kv"],
                step["block_table"],
                req_idx[q0:q1],
                topk_buf[q0:q1],
                core.softmax_scale,
                group=g,
                ws_rows=ws_rows,
                sched=ctx.sched,
                pool_row=core._pool_row[L.kv_source],
                tokens_per_block=step["tokens_per_block"],
                stride_factor=core._stride_factor,
                idx_topk=core.idx_topk,
                recompute_idx=selects,
                keep_ws=keep_ws,
            )
            scale_end = scale_buf.shape[1] if (not has_gen and idx == last_group) else q1
            self._v_up_quantize_into(L, lat, codes, scale_buf, q0, scale_end)

    def _v_up_quantize_into(self, L, lat, codes, scale_buf, row_offset: int, scale_end: int):
        v_up_fp8_quantize_into(
            lat, L.v_b_t, codes, scale_buf, row_offset, scale_end, use_pdl=self.core._use_pdl
        )

    def _dense_prequant(self, o_fp8, o_fp8_s, L, out: torch.Tensor | None = None):
        gu = torch.empty(
            (o_fp8.shape[0], L.mlp_gu.shape[0]), dtype=torch.bfloat16, device=o_fp8.device
        )
        fp8_prequantized_swap_ab_gemm(
            o_fp8, o_fp8_s, L.mlp_gu, L.mlp_gu_s, torch.bfloat16, True, out=gu
        )
        codes, scale = silu_and_mul_fp8_quantize(gu, use_pdl=self.core._use_pdl)
        del gu
        return fp8_prequantized_swap_ab_gemm(
            codes, scale, L.mlp_dn, L.mlp_dn_s, torch.bfloat16, True, out=out
        )

    def _dense(self, o, L):
        o_fp8, o_fp8_s = fp8_quantize_1x128_packed_ue8m0(o)
        return self._dense_prequant(o_fp8, o_fp8_s, L)

    def _dense_into(self, o_fp8, o_fp8_s, L, out: torch.Tensor) -> None:
        self._dense_prequant(o_fp8, o_fp8_s, L, out=out)

    def _moe(
        self,
        o_pack: list[torch.Tensor],
        L,
        residual,
        counts: tuple[int, ...],
        shared_buf: torch.Tensor | None = None,
        *,
        emit_fp8: bool = False,
    ):
        core = self.core
        m = L.moe
        o, o_fp8, o_fp8_s, codes, scales = o_pack
        o_pack.clear()
        one_shot = use_one_shot(counts, core.moe_comm)
        a2a = None if one_shot else get_a2a(core.moe_comm)
        if a2a is not None:
            ids, weights = _own_routing(core, m, o)
            del o
            gathered = moe_dispatch(codes, scales, ids, weights, counts, core.moe_comm)
            del codes, scales, weights
            skip_empty = max(counts) <= _PREFILL_SKIP_EMPTY_MAX_ROWS
            routed_all = self._routed_experts_fn(
                core,
                m,
                gathered,
                moe_combine_payload(counts, core.moe_comm),
                finalize=skip_empty,
                skip_empty=skip_empty,
            )
            del gathered, ids
            rows = o_fp8.shape[0]
            comm_stream = (
                getattr(self, "_comm_stream", None)
                if o_fp8.is_cuda and _PREFILL_OVERLAP_MIN_ROWS <= rows <= _PREFILL_OVERLAP_MAX_ROWS
                else None
            )
            if comm_stream is not None:
                main = torch.cuda.current_stream()
                shared_stream = getattr(self, "_shared_green_stream", None)
                if shared_stream is not None:
                    shared = torch.empty(
                        (rows, core.hidden), dtype=residual.dtype, device=residual.device
                    )
                    self._moe_fork.record(main)
                    comm_stream.wait_event(self._moe_fork)
                    shared_stream.wait_event(self._moe_fork)
                    with torch.cuda.stream(comm_stream):
                        routed = a2a_moe_combine(routed_all, a2a)
                        self._moe_join.record(comm_stream)
                    orig_sms = _deep_gemm.get_num_sms()
                    _deep_gemm.set_num_sms(self._shared_green_sms)
                    try:
                        with torch.cuda.stream(shared_stream):
                            self._dense_prequant(o_fp8, o_fp8_s, L, out=shared)
                            self._shared_join.record(shared_stream)
                    finally:
                        _deep_gemm.set_num_sms(orig_sms)
                    main.wait_event(self._moe_join)
                    main.wait_event(self._shared_join)
                    del o_fp8, o_fp8_s, routed_all
                else:
                    self._moe_fork.record(main)
                    comm_stream.wait_event(self._moe_fork)
                    with torch.cuda.stream(comm_stream):
                        routed = a2a_moe_combine(routed_all, a2a)
                        self._moe_join.record(comm_stream)
                    shared = self._dense_prequant(o_fp8, o_fp8_s, L)
                    del o_fp8, o_fp8_s
                    main.wait_event(self._moe_join)
                    del routed_all
                res = moe_combine_epilogue(
                    routed,
                    shared,
                    residual,
                    L.next_norm,
                    core.eps,
                    emit_fp8=emit_fp8,
                    use_pdl=core._use_pdl,
                )
                del shared
                self._moe_done.record(main)
                comm_stream.wait_event(self._moe_done)
                del routed
            else:
                routed = a2a_moe_combine(routed_all, a2a)
                del routed_all
                shared = self._dense_prequant(o_fp8, o_fp8_s, L)
                del o_fp8, o_fp8_s
                res = moe_combine_epilogue(
                    routed,
                    shared,
                    residual,
                    L.next_norm,
                    core.eps,
                    emit_fp8=emit_fp8,
                    use_pdl=core._use_pdl,
                )
                del routed, shared
            if emit_fp8:
                x, x_fp8_c, x_fp8_s = res
                return x, (x_fp8_c, x_fp8_s), residual
            return res, None, residual
        overlap = shared_buf is not None and core._side_stream is not None
        if overlap:
            main = torch.cuda.current_stream()
            side = core._side_stream
            self._moe_fork.record(main)
            side.wait_event(self._moe_fork)
            with torch.cuda.stream(side):
                self._dense_into(o_fp8, o_fp8_s, L, shared_buf)
                self._moe_join.record(side)
            shared = shared_buf
        else:
            shared = self._dense_prequant(o_fp8, o_fp8_s, L)
            del o_fp8, o_fp8_s
        ids, weights = _own_routing(core, m, o)
        del o
        gathered = moe_dispatch(codes, scales, ids, weights, counts, core.moe_comm)
        del codes, scales, weights
        if (
            one_shot
            and sum(counts) <= core.expert_call_tokens
            and core.topk <= 4
            and self._allow_sparse_moe
        ):
            permuted, idx, g_weights = _routed_experts_permuted(core, m, gathered)
            del gathered
            if overlap:
                main.wait_event(self._moe_join)
                del o_fp8, o_fp8_s
            res = lamport_moe_combine_sparse(
                permuted,
                idx,
                g_weights,
                ids,
                shared,
                residual,
                L.next_norm,
                core.eps,
                counts,
                core.local_experts,
                core.moe_comm.lamport,
                emit_fp8=emit_fp8,
            )
            del permuted, idx, g_weights, ids
            if emit_fp8:
                x, x_fp8_c, x_fp8_s = res
                return x, (x_fp8_c, x_fp8_s), residual
            return res, None, residual
        routed_all = self._routed_experts_fn(
            core, m, gathered, moe_combine_payload(counts, core.moe_comm)
        )
        del gathered, ids
        if overlap:
            main.wait_event(self._moe_join)
            del o_fp8, o_fp8_s
        res = moe_combine(
            routed_all,
            shared,
            residual,
            L.next_norm,
            core.eps,
            counts,
            core.moe_comm,
            emit_fp8=emit_fp8,
            use_pdl=core._use_pdl,
        )
        if emit_fp8:
            x, x_fp8_c, x_fp8_s = res
            return x, (x_fp8_c, x_fp8_s), residual
        return res, None, residual

    def _topk_buf(self, step, rows: int, tc: int, skip_ctx: bool, skip_gen: bool):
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

    def _ctx_workspace(self, step, tc: int, dev, *, estimating: bool = False) -> SimpleNamespace:
        room = self.core.ctx_workspace_rows
        n = step["num_contexts"]
        kv, new = step["host_cu_ctx_kv"], step["host_cu_ctx_new"]
        assert new[n] == tc, (new[n], tc)
        cu = step["cu_ctx_kv"]
        groups, sizes = [], set()
        r0 = 0

        def _use_decode(r: int) -> bool:
            req_kv = kv[r + 1] - kv[r]
            req_new = new[r + 1] - new[r]
            return req_kv > room or req_new <= _small_ctx_decode_threshold(req_kv)

        while r0 < n:
            r1 = r0 + 1
            if _use_decode(r0):
                while r1 < n and _use_decode(r1):
                    r1 += 1
                rows = new[r1] - new[r0]
                bounds = [
                    (lo, min(lo + _CTX_DECODE_ROWS, rows))
                    for lo in range(0, rows, _CTX_DECODE_ROWS)
                ]
                sizes.update(hi - lo for lo, hi in bounds)
                groups.append(
                    SimpleNamespace(rows=(new[r0], new[r1]), n_kv=None, sub_batches=bounds)
                )
                r0 = r1
                continue
            while r1 < n and not _use_decode(r1) and kv[r1 + 1] - kv[r0] <= room:
                r1 += 1
            n_kv = kv[r1] - kv[r0]
            kv_req = torch.repeat_interleave(
                torch.arange(r0, r1, dtype=torch.int32, device=dev),
                cu[r0 + 1 : r1 + 1] - cu[r0:r1],
                output_size=n_kv,
            )
            kv_pos = (torch.arange(kv[r0], kv[r1], device=dev) - cu[:-1][kv_req]).to(torch.int32)
            groups.append(
                SimpleNamespace(
                    rows=(new[r0], new[r1]),
                    kv_req=kv_req,
                    kv_pos=kv_pos,
                    ws_off=(cu[:-1] - kv[r0]).to(torch.int32) if r1 - r0 > 1 else None,
                    idx=None,
                    n_kv=n_kv,
                    kept_ws={},
                )
            )
            r0 = r1
        ws_kvs = [g.n_kv for g in groups if g.n_kv is not None]
        ws_rows_needed = max(ws_kvs, default=0)
        can_keep_shared = 0 < sum(ws_kvs) <= room // 2
        ws_cap = (
            room if (estimating or not getattr(self, "_ws_profiled", False)) else ws_rows_needed
        )
        return SimpleNamespace(
            groups=groups,
            sched={rows: get_mla_metadata()[0] for rows in sizes},
            ws_rows_needed=ws_rows_needed,
            ws_cap=ws_cap,
            can_keep_shared=can_keep_shared,
        )

    def _attention(
        self,
        step,
        L,
        x,
        pos,
        req_idx,
        topk_buf,
        s,
        ctx,
        tc,
        skip_ctx,
        skip_gen,
        x_fp8_ref: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ):
        core = self.core
        rows = x.shape[0]
        if L.indexer is not None:
            self._indexer(step, x, pos, L, topk_buf, tc, skip_ctx, skip_gen)
        q_size = rows * _FLASH_MLA_HEADS * core.lat_dim
        q_buf = torch.empty([q_size], dtype=torch.bfloat16, device=x.device)
        fq = q_buf.view(rows, _FLASH_MLA_HEADS, core.lat_dim)
        if x_fp8_ref:
            x_fp8_c, x_fp8_s = x_fp8_ref.pop()
            q = fp8_prequantized_swap_ab_gemm(x_fp8_c, x_fp8_s, L.wq, L.wq_s, torch.bfloat16, True)
            del x_fp8_c, x_fp8_s
        else:
            q = self._linear_fp8(x, L.wq, L.wq_s)
        q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
        rope_table = core._rope.indexer if (L.rope and L.owner) else None
        ssmax_scaling_fused_q(
            q3, pos, L.ssmax_s, L.ssmax_b, q3, fq[..., core.kv_lora :], L.rope,
            rope_table=rope_table, use_pdl=core._use_pdl,
        )  # fmt: skip
        bmm_out(
            torch.transpose(q3[..., : L.nope], 0, 1), L.k_b,
            torch.transpose(fq[..., : core.kv_lora], 0, 1),
        )  # fmt: skip
        del q, q3
        if L.owner:
            ds_mla_rope_append(
                self._latent(x, L, s.nope_lat), None, pos, core._rope.indexer, req_idx,
                step["block_table"], step["latent_pool"], core._pool_row[L.index], L.rope,
            )  # fmt: skip
        codes = q_buf.view(torch.float8_e4m3fn)[: rows * core.heads * core.v_dim].view(
            rows, core.heads * core.v_dim
        )
        scale_ld = (rows + 3) // 4 * 4
        scale_buf = torch.empty((core.heads // 4, scale_ld), dtype=torch.int32, device=x.device)
        if tc:
            keep_shared = ctx.can_keep_shared and core.shared_source[L.kv_source]
            if ctx.ws_rows_needed > 0 and not keep_shared:
                self._ws_profiled = True
                ws_rows = torch.empty(
                    [ctx.ws_cap, core.lat_dim], dtype=torch.bfloat16, device=x.device
                )
            else:
                ws_rows = None
            self._attn_ctx(
                step, L, fq[:tc], codes, scale_buf, req_idx, topk_buf, ctx, ws_rows, rows > tc
            )
            del ws_rows
        if rows > tc:
            slots = convert_req_index_to_global(
                req_idx[tc:], step["block_table"], topk_buf[tc:], step["tokens_per_block"],
                core.idx_topk, core._stride_factor, core._pool_row[L.kv_source],
            )  # fmt: skip
            lat = torch.empty(
                [rows - tc, core.heads, core.kv_lora], dtype=torch.bfloat16, device=x.device
            )
            flash_mla_sparse_decode(
                fq[tc:], step["latent_kv"], slots, s.sched, core.softmax_scale, lat
            )
            self._v_up_quantize_into(L, lat, codes, scale_buf, tc, scale_ld)
        return fp8_prequantized_swap_ab_gemm(
            codes, scale_buf[:, :rows].t(), L.wo, L.wo_s, torch.bfloat16, True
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
        assert rows == step["num_tokens"], (rows, step["num_tokens"])
        counts = _rank_counts(core, step, rows)
        tc = step["num_ctx_tokens"]
        gen = rows - tc
        skip_ctx = step["skip_ctx"]
        skip_gen = step["skip_gen"] if gen else True
        pos = torch.reshape(position_ids, [-1])
        req_idx = step["req_idx_per_token"][:rows]
        topk_buf = self._topk_buf(step, rows, tc, skip_ctx, skip_gen)
        scratch = SimpleNamespace(
            nope_lat=torch.zeros([rows, core.lat_dim], dtype=h.dtype, device=dev),
            sched=get_mla_metadata()[0],
        )
        estimating = bool(
            getattr(
                getattr(attn_metadata, "kv_cache_manager", None),
                "is_estimating_kv_cache",
                False,
            )
        )
        ctx = self._ctx_workspace(step, tc, dev, estimating=estimating) if tc else None

        x = flashinfer_rmsnorm(h, self._norm0, core.eps, use_pdl=core._use_pdl)
        x_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        residual = h if inputs_embeds is None else h.clone()
        shared_buf = (
            torch.empty([rows, core.hidden], dtype=h.dtype, device=dev)
            if _PREFILL_OVERLAP_MIN_ROWS <= rows <= _PREFILL_OVERLAP_MAX_ROWS
            and h.is_cuda
            and (use_one_shot(counts, core.moe_comm) or not _has_a2a(core.moe_comm))
            else None
        )
        spec_metadata = kwargs.get("spec_metadata")
        last_layer = len(self._layers) - 1
        for layer_idx, L in enumerate(self._layers):
            emit_next_fp8 = layer_idx < last_layer
            x_fp8_ref = [x_fp8] if x_fp8 is not None else None
            x_fp8 = None
            wo_out = self._attention(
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
                x_fp8_ref=x_fp8_ref,
            )
            del x, x_fp8_ref
            if L.moe is None:
                o_fp8, o_fp8_s, residual = fused_add_rmsnorm_fp8_quantize(
                    wo_out, residual, L.ffn_norm, core.eps, use_pdl=core._use_pdl
                )
                del wo_out
                dense_out = self._dense_prequant(o_fp8, o_fp8_s, L)
                del o_fp8, o_fp8_s
                if emit_next_fp8:
                    x, x_fp8_c, x_fp8_s, residual = fused_add_rmsnorm_bf16_fp8_quantize(
                        dense_out, residual, L.next_norm, core.eps, use_pdl=core._use_pdl
                    )
                    x_fp8 = (x_fp8_c, x_fp8_s)
                    del x_fp8_c, x_fp8_s
                else:
                    x, residual = flashinfer_fused_add_rmsnorm(
                        dense_out, residual, L.next_norm, core.eps, use_pdl=core._use_pdl
                    )
                del dense_out
            else:
                o_pack = list(
                    fused_add_rmsnorm_fp8_fp4_quantize(
                        wo_out, residual, L.ffn_norm, L.moe.gscale, core.eps, use_pdl=core._use_pdl
                    )
                )
                del wo_out
                residual = o_pack.pop()
                x, x_fp8, residual = self._moe(
                    o_pack,
                    L,
                    residual,
                    counts,
                    shared_buf=shared_buf,
                    emit_fp8=emit_next_fp8,
                )
                del o_pack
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
    """Generation-only steps (including DSpark verification); CUDA-graph captured."""

    _routed_experts_fn = staticmethod(_routed_experts_fp4)
    _allow_sparse_moe: bool = True

    def __init__(self, core: MistralLarge4DepModelingV2) -> None:
        self.core = core
        self._routed_experts_fn = (
            _routed_experts_ultra if core._sm103_moe is not None else _routed_experts_fp4
        )
        self._allow_sparse_moe = core._sm103_moe is None
        self._contract_pending = step_contract_enabled()
        self._layers = _layer_views(core)
        self._embed = core.w["embed"]
        self._norm0 = core.w["l0_attn_norm"]
        self._latent_stream = core._side_stream
        self._latent_fork = torch.cuda.Event()
        self._latent_join = torch.cuda.Event()
        self._keys_fork = torch.cuda.Event()
        self._keys_ready = torch.cuda.Event()
        self._latent_ready = torch.cuda.Event()
        self._codes_ready = torch.cuda.Event()

    def _check_step_contract(self, md) -> None:
        if not self._contract_pending:
            return
        try:
            self.step_args(md)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def step_args(self, md: TrtllmAttentionMetadata) -> dict:
        step = _step_common(md, self.core.indexer_layers)
        step.update(num_contexts=0, num_ctx_tokens=0)
        if self.core._sparse_decode is not None:
            draft = md.draft_kv_cache_manager
            state = getattr(md, "sparse_offload_state", None)
            seq_lens = md.seq_lens
            if (
                md.num_contexts
                or md.is_ragged_verify
                or not md.num_seqs
                or seq_lens is None
                or seq_lens.device.type != "cpu"
                or seq_lens.numel() != md.num_seqs
                or not torch.all(seq_lens == md.num_tokens // md.num_seqs)
                or draft is None
                or draft is md.kv_cache_manager
                or getattr(draft, "_enable_kv_cache_offload", False)
                or state is None
            ):
                raise ValueError(
                    "ML4 sparse decode needs uniform queries and separate dense draft KV"
                )
            step["offload_state"] = state
        return step

    def _linear_fp8(self, x, w, w_s):
        codes, scale = fp8_quantize_1x128_packed_ue8m0(x)
        return fp8_prequantized_swap_ab_gemm(codes, scale, w, w_s, torch.bfloat16, True)

    def _can_use_fused_wkv_append(
        self, step, x: torch.Tensor, pos: torch.Tensor, req_idx: torch.Tensor, L, sparse
    ) -> bool:
        del pos, req_idx
        return (
            sparse is None
            and L.can_fused_wkv_append
            and self.core._pool_row[L.index] >= 0
            and 0 < x.shape[0] <= _DEP_BF16_FUSED_MAX_ROWS
            and x.is_contiguous()
            and x.data_ptr() % 16 == 0
            and step["latent_pool"] is not None
        )

    def _can_use_fused_ix_keys(
        self, step, x: torch.Tensor, pos: torch.Tensor, table: torch.Tensor, L, k_pool: torch.Tensor
    ) -> bool:
        del step, pos, table
        return (
            L.can_fused_ix_keys
            and 0 < x.shape[0] <= _DEP_BF16_FUSED_MAX_ROWS
            and x.is_contiguous()
            and x.data_ptr() % 16 == 0
            and k_pool is not None
        )

    def _latent(self, x, L, nope_lat):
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

    def _append_latent(self, step, x, pos, req_idx, L, nope_lat, sparse) -> None:
        """Compute `[RMSNorm(c_kv) | k_pe]` and append to the resident pool or sparse arena."""
        core = self.core
        if self._can_use_fused_wkv_append(step, x, pos, req_idx, L, sparse):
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
            sparse is None
            and x.shape[0] > _FUSED_KV_NORM_ROPE_MIN_TOKENS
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
        if sparse is None:
            ds_mla_rope_append(
                lat, None, pos, core._rope.indexer, req_idx,
                step["block_table"], step["latent_pool"], core._pool_row[L.index], L.rope,
            )  # fmt: skip
        else:
            sparse.wait_for_write(L.index)
            ds_mla_rope_append_arena(
                lat, None, sparse.positions, core._rope.indexer, sparse.write_slots,
                sparse.cache.arena, L.rope, sparse.cache.offsets[L.index],
            )  # fmt: skip

    def _indexer_keys(self, step, x, pos, L):
        """Project and scatter this step's indexer keys, returning `kw_w` `[rows, 32]`."""
        core = self.core
        ix = L.indexer
        table = core._rope.indexer if ix.rope else core._rope.identity
        k_pool = step["ix_pools"][L.index]
        if DecodeTarget._can_use_fused_ix_keys(self, step, x, pos, table, L, k_pool):
            return ml4_ix_wk_wp_cache_update(
                x,
                ix.wk_wp,
                ix.k_norm_w,
                ix.k_norm_b,
                pos,
                table,
                k_pool,
                step["slot_mapping_fp8"],
                step["slot_mapping_scale"],
                use_pdl=core._use_pdl,
                include_wp=True,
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
        self, step, x, pos, L, topk_buf, skip_gen: bool = False, *, kw=None, keys_ready=None
    ):
        if kw is None:
            kw = DecodeTarget._indexer_keys(self, step, x, pos, L)
        if skip_gen:
            return
        core = self.core
        ix = L.indexer
        rows = x.shape[0]
        table = core._rope.indexer if ix.rope else core._rope.identity
        q = layer_norm_fp8_block_scale_linear(
            x, ix.q_norm_w, ix.q_norm_b, core.idx_eps, ix.wq_b, ix.wq_b_s, use_pdl=core._use_pdl
        )
        q = torch.reshape(q, [rows, core.idx_heads, -1])
        q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
        weights = torch.empty([rows, core.idx_heads], dtype=torch.float32, device=x.device)
        if keys_ready is not None:
            keys_ready.wait()
        kw_w = kw if kw.shape[-1] == core.idx_heads else kw[:, core.idx_dim :]
        q_fp8, weights = ssmax_indexer_q_side_fused(
            q, pos, ix.ssmax_s, ix.ssmax_b, table, kw_w,
            core.idx_weight_scale, q_fp8, weights, use_pdl=core._use_pdl,
        )  # fmt: skip
        num_gens = step["num_seqs"]
        next_n = rows // num_gens
        kv_lens = step["kv_lens_cuda"][:num_gens]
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
        dsa_indexer_topk_decode(
            logits, kv_lens, topk_buf, next_n,
            step["radix_aux_indices"], step["radix_aux_logits"],
            selector=core._ix_topk_selector,
        )  # fmt: skip

    def _dense_prequant(self, o_fp8, o_fp8_s, L, out: torch.Tensor | None = None):
        gu = torch.empty(
            (o_fp8.shape[0], L.mlp_gu.shape[0]), dtype=torch.bfloat16, device=o_fp8.device
        )
        fp8_prequantized_swap_ab_gemm(
            o_fp8, o_fp8_s, L.mlp_gu, L.mlp_gu_s, torch.bfloat16, True, out=gu
        )
        codes, scale = silu_and_mul_fp8_quantize(gu, use_pdl=self.core._use_pdl)
        del gu
        return fp8_prequantized_swap_ab_gemm(
            codes, scale, L.mlp_dn, L.mlp_dn_s, torch.bfloat16, True, out=out
        )

    def _dense(self, o, L):
        o_fp8, o_fp8_s = fp8_quantize_1x128_packed_ue8m0(o)
        return self._dense_prequant(o_fp8, o_fp8_s, L)

    @staticmethod
    def _can_use_fused_quant_runtime(x: torch.Tensor, residual: torch.Tensor) -> bool:
        return (
            x.shape[0] >= _DECODE_FUSED_QUANT_MIN_ROWS
            and x.stride(1) == 1
            and residual.stride(1) == 1
            and x.data_ptr() != residual.data_ptr()
        )

    def _moe(
        self,
        o_or_pack,
        L,
        residual,
        counts: tuple[int, ...],
        *,
        emit_fp8: bool = False,
    ):
        core = self.core
        m = L.moe
        prequant = isinstance(o_or_pack, list)
        if prequant:
            o, o_fp8, o_fp8_s, codes, scales = o_or_pack
            o_or_pack.clear()
        else:
            o = o_or_pack
            o_fp8 = o_fp8_s = codes = scales = None
        one_shot = use_one_shot(counts, core.moe_comm)
        use_sparse = (
            self._allow_sparse_moe
            and one_shot
            and sum(counts) <= core.expert_call_tokens
            and core.topk <= 4
        )
        emit = bool(emit_fp8) and residual.shape[0] >= _DECODE_FUSED_QUANT_MIN_ROWS
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            side = core._side_stream
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            if prequant:
                with torch.cuda.stream(side):
                    shared = self._dense_prequant(o_fp8, o_fp8_s, L)
            else:
                with torch.cuda.stream(side):
                    codes, scales = _own_codes(m, o)
                    self._codes_ready.record()
                    shared = self._dense(o, L)
        else:
            # Eager decode stays serial on the main stream to avoid record_stream overhead.
            shared = None
        if not use_sparse:
            ids, weights = _own_routing(core, m, o)
            if not prequant:
                if capturing:
                    self._codes_ready.wait()
                else:
                    codes, scales = _own_codes(m, o)
            gathered = moe_dispatch(codes, scales, ids, weights, counts, core.moe_comm)
            del codes, scales, weights
            routed_all = self._routed_experts_fn(
                core, m, gathered, moe_combine_payload(counts, core.moe_comm), finalize=False
            )
            del gathered, ids
            a2a = None if one_shot else get_a2a(core.moe_comm)
            if a2a is not None:
                routed = a2a_moe_combine(routed_all, a2a)
                del routed_all
                if capturing:
                    main.wait_stream(side)
                else:
                    shared = (
                        self._dense_prequant(o_fp8, o_fp8_s, L) if prequant else self._dense(o, L)
                    )
                if prequant:
                    del o_fp8, o_fp8_s
                res = moe_combine_epilogue(
                    routed,
                    shared,
                    residual,
                    L.next_norm,
                    core.eps,
                    emit_fp8=emit,
                    use_pdl=core._use_pdl,
                )
                del routed, shared
                if emit:
                    x, x_fp8_c, x_fp8_s = res
                    return x, (x_fp8_c, x_fp8_s), residual
                return (res, None, residual) if prequant else (res, residual)
            if capturing:
                main.wait_stream(side)
            else:
                shared = self._dense_prequant(o_fp8, o_fp8_s, L) if prequant else self._dense(o, L)
            if prequant:
                del o_fp8, o_fp8_s
            res = moe_combine(
                routed_all,
                shared,
                residual,
                L.next_norm,
                core.eps,
                counts,
                core.moe_comm,
                emit_fp8=emit,
                use_pdl=core._use_pdl,
            )
            del routed_all, shared
            if emit:
                x, x_fp8_c, x_fp8_s = res
                return x, (x_fp8_c, x_fp8_s), residual
            return (res, None, residual) if prequant else (res, residual)
        if not capturing:
            ids, weights = _own_routing(core, m, o)
            if not prequant:
                codes, scales = _own_codes(m, o)
            shared = self._dense_prequant(o_fp8, o_fp8_s, L) if prequant else self._dense(o, L)
            if prequant:
                del o_fp8, o_fp8_s
            gathered = moe_dispatch(codes, scales, ids, weights, counts, core.moe_comm)
            del codes, scales, weights
            permuted, idx, g_weights = _routed_experts_permuted(core, m, gathered)
            del gathered
        else:
            ids, weights = _own_routing(core, m, o)
            if not prequant:
                self._codes_ready.wait()
            gathered = moe_dispatch(codes, scales, ids, weights, counts, core.moe_comm)
            del codes, scales, weights
            permuted, idx, g_weights = _routed_experts_permuted(core, m, gathered)
            del gathered
            main.wait_stream(side)
            if prequant:
                del o_fp8, o_fp8_s
        res = lamport_moe_combine_sparse(
            permuted,
            idx,
            g_weights,
            ids,
            shared,
            residual,
            L.next_norm,
            core.eps,
            counts,
            core.local_experts,
            core.moe_comm.lamport,
            emit_fp8=emit,
        )
        del permuted, idx, g_weights, ids, shared
        if emit:
            x, x_fp8_c, x_fp8_s = res
            return x, (x_fp8_c, x_fp8_s), residual
        return (res, None, residual) if prequant else (res, residual)

    def _attention(
        self,
        step,
        L,
        x,
        pos,
        req_idx,
        topk_buf,
        s,
        skip_gen: bool,
        capturing: bool,
        x_fp8_ref: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ):
        core = self.core
        rows = x.shape[0]
        fq = s.fused_q
        side = self._latent_stream
        kw, keys_ready = None, None
        if L.indexer is not None:
            if capturing:
                self._keys_fork.record()
                with torch.cuda.stream(side):
                    self._keys_fork.wait()
                    kw = self._indexer_keys(step, x, pos, L)
                    self._keys_ready.record()
                keys_ready = self._keys_ready
            else:
                kw = self._indexer_keys(step, x, pos, L)

        use_fused_q = rows <= (_SSMAX_ABSORB_MAX_ROWS if L.rope else _SSMAX_ABSORB_NOPE_MAX_ROWS)
        latent = None
        latent_on_main = L.owner and L.indexer is None and capturing
        sparse = s.offload if core._pool_row[L.index] < 0 else None
        if sparse is not None:
            # Publish the write slots before either branch can append. When capturing an
            # indexed group leader with a fetch stream, overlap write reservation on
            # fetch_stream with _indexer (main) and q_proj/absorb/latent (side).
            sparse.prepare(
                L.index,
                async_on_fetch=(
                    capturing and L.indexer is not None and sparse._prefetch is not None
                ),
            )

        def append(lat: torch.Tensor, query_tail: torch.Tensor | None) -> None:
            if sparse is None:
                ds_mla_rope_append(
                    lat, query_tail, pos, core._rope.indexer, req_idx,
                    step["block_table"], step["latent_pool"], core._pool_row[L.index], L.rope,
                )  # fmt: skip
            else:
                sparse.wait_for_write(L.index)
                ds_mla_rope_append_arena(
                    lat, query_tail, sparse.positions, core._rope.indexer, sparse.write_slots,
                    sparse.cache.arena, L.rope, sparse.cache.offsets[L.index],
                )  # fmt: skip

        use_fused_kv_append = (
            sparse is None
            and rows > _FUSED_KV_NORM_ROPE_MIN_TOKENS
            and core.kv_lora == 512
            and core.rope_dim == 64
        )

        def select():
            nonlocal latent
            if L.indexer is not None and not skip_gen:
                self._indexer(step, x, pos, L, topk_buf, False, kw=kw, keys_ready=keys_ready)
            if latent_on_main:
                if use_fused_q:
                    self._append_latent(step, x, pos, req_idx, L, s.nope_lat, sparse)
                else:
                    latent = (
                        cublas_mm(x, L.wkv_a)
                        if use_fused_kv_append
                        else self._latent(x, L, s.nope_lat)
                    )
                    self._latent_ready.record()
            if sparse is not None:
                return sparse.select(L.index)
            return convert_req_index_to_global(
                req_idx, step["block_table"], topk_buf, step["tokens_per_block"], core.idx_topk,
                core._stride_factor, core._pool_row[L.kv_source],
            )  # fmt: skip

        def query():
            if x_fp8_ref:
                x_fp8_c, x_fp8_s = x_fp8_ref.pop()
                q = fp8_prequantized_swap_ab_gemm(
                    x_fp8_c, x_fp8_s, L.wq, L.wq_s, torch.bfloat16, True
                )
                del x_fp8_c, x_fp8_s
            else:
                q = self._linear_fp8(x, L.wq, L.wq_s)
            q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
            if use_fused_q:
                rope_table = core._rope.indexer if L.rope else None
                ssmax_q_absorb_rope(
                    q3,
                    L.k_b,
                    pos,
                    L.ssmax_s,
                    L.ssmax_b,
                    fq,
                    L.rope,
                    rope_table=rope_table,
                    use_pdl=core._use_pdl,
                )
                if L.owner and not latent_on_main:
                    self._append_latent(step, x, pos, req_idx, L, s.nope_lat, sparse)
            else:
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
                bmm_out(
                    torch.transpose(q3[..., : L.nope], 0, 1), L.k_b,
                    torch.transpose(fq[..., : core.kv_lora], 0, 1),
                )  # fmt: skip
                if L.owner:
                    if latent_on_main:
                        self._latent_ready.wait()
                        lat = latent
                    elif use_fused_kv_append:
                        lat = cublas_mm(x, L.wkv_a)
                    else:
                        lat = self._latent(x, L, s.nope_lat)
                    if use_fused_kv_append:
                        fused_kv_norm_rope_append(
                            lat,
                            L.kv_norm,
                            core.eps,
                            fq,
                            pos,
                            core._rope.indexer,
                            req_idx,
                            step["block_table"],
                            step["latent_pool"],
                            core._pool_row[L.index],
                            L.rope,
                        )
                    else:
                        append(lat, fq)

        slots, _ = _run_parallel_in_capture(
            select, query, self._latent_fork, self._latent_join, side
        )
        if sparse is not None:
            sparse.wait_for_fetch(L.index)
        kv, sched = (
            (step["latent_kv"], s.sched) if sparse is None else (sparse.cache.arena, sparse.sched)
        )
        lat = flash_mla_sparse_decode(
            s.fused_q, kv, slots, sched, core.softmax_scale, None,
            topk_length=s.topk_len, s_q=s.s_q,
        )  # fmt: skip
        return mla_v_up_fp8_block_scale_linear(lat, L.v_b_t, L.wo, L.wo_s, use_pdl=core._use_pdl)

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
        num_seqs = step["num_seqs"]
        assert rows == step["num_tokens"] and rows % num_seqs == 0, (
            rows,
            step["num_tokens"],
            num_seqs,
        )
        counts = _rank_counts(core, step, rows)
        skip_gen = step["skip_gen"]
        capturing = torch.cuda.is_current_stream_capturing()
        pos = torch.reshape(position_ids, [-1])
        req_idx = step["req_idx_per_token"][:rows]
        topk_buf = (
            step["topk_indices_buffer"][:rows]
            if skip_gen
            else torch.empty([rows, core.idx_topk], dtype=torch.int32, device=dev)
        )
        next_n = rows // num_seqs
        s_q = next_n if next_n > 1 and num_seqs >= _FLASH_MLA_SQ_MIN_SEQS else 1
        kv_lens = step["kv_lens_cuda"][:num_seqs]
        topk_len = (
            torch.clamp(kv_lens, 0, core.idx_topk)
            if s_q > 1
            else _selection_lengths(kv_lens, next_n, core.idx_topk)
        )
        scratch = SimpleNamespace(
            fused_q=torch.empty([rows, _FLASH_MLA_HEADS, core.lat_dim], dtype=h.dtype, device=dev),
            nope_lat=torch.zeros([rows, core.lat_dim], dtype=h.dtype, device=dev),
            sched=get_mla_metadata()[0],
            offload=(
                SparseDecodeStep(core._sparse_decode, step["offload_state"], pos, kv_lens, topk_buf)
                if core._sparse_decode is not None
                else None
            ),
            topk_len=topk_len,
            s_q=s_q,
        )

        x = flashinfer_rmsnorm(h, self._norm0, core.eps, use_pdl=core._use_pdl)
        x_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        residual = h if inputs_embeds is None else h.clone()
        spec_metadata = kwargs.get("spec_metadata")
        last_layer = len(self._layers) - 1
        jit_scope = (
            decode_jit_warmup_scope(rows)
            if AutoTuner.get().is_tuning_mode
            else contextlib.nullcontext()
        )
        with jit_scope:
            for layer_idx, L in enumerate(self._layers):
                emit_next_fp8 = layer_idx < last_layer
                x_fp8_ref = [x_fp8] if x_fp8 is not None else None
                x_fp8 = None
                wo_out = self._attention(
                    step,
                    L,
                    x,
                    pos,
                    req_idx,
                    topk_buf,
                    scratch,
                    skip_gen,
                    capturing,
                    x_fp8_ref=x_fp8_ref,
                )
                del x, x_fp8_ref
                if L.moe is None:
                    if L.can_fused_ffn_quant and self._can_use_fused_quant_runtime(
                        wo_out, residual
                    ):
                        o_fp8, o_fp8_s, residual = fused_add_rmsnorm_fp8_quantize(
                            wo_out, residual, L.ffn_norm, core.eps, use_pdl=core._use_pdl
                        )
                        del wo_out
                        dense_out = self._dense_prequant(o_fp8, o_fp8_s, L)
                        del o_fp8, o_fp8_s
                    else:
                        o, residual = flashinfer_fused_add_rmsnorm(
                            wo_out, residual, L.ffn_norm, core.eps, use_pdl=core._use_pdl
                        )
                        del wo_out
                        dense_out = self._dense(o, L)
                        del o
                    if (
                        emit_next_fp8
                        and L.can_fused_next_quant
                        and self._can_use_fused_quant_runtime(dense_out, residual)
                    ):
                        x, x_fp8_c, x_fp8_s, residual = fused_add_rmsnorm_bf16_fp8_quantize(
                            dense_out, residual, L.next_norm, core.eps, use_pdl=core._use_pdl
                        )
                        x_fp8 = (x_fp8_c, x_fp8_s)
                        del x_fp8_c, x_fp8_s
                    else:
                        x, residual = flashinfer_fused_add_rmsnorm(
                            dense_out, residual, L.next_norm, core.eps, use_pdl=core._use_pdl
                        )
                    del dense_out
                else:
                    if L.can_fused_ffn_fp4_quant and self._can_use_fused_quant_runtime(
                        wo_out, residual
                    ):
                        o_pack = list(
                            fused_add_rmsnorm_fp8_fp4_quantize(
                                wo_out,
                                residual,
                                L.ffn_norm,
                                L.moe.gscale,
                                core.eps,
                                use_pdl=core._use_pdl,
                            )
                        )
                        del wo_out
                        residual = o_pack.pop()
                        x, x_fp8, residual = self._moe(
                            o_pack, L, residual, counts, emit_fp8=emit_next_fp8
                        )
                        del o_pack
                    else:
                        o, residual = flashinfer_fused_add_rmsnorm(
                            wo_out, residual, L.ffn_norm, core.eps, use_pdl=core._use_pdl
                        )
                        del wo_out
                        res_moe = self._moe(o, L, residual, counts, emit_fp8=emit_next_fp8)
                        del o
                        if len(res_moe) == 3:
                            x, x_fp8, residual = res_moe
                        else:
                            x, residual = res_moe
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
    """SM103 DEP BF16 DSpark backbone and fused recurrent Markov head."""

    _supports_raw_greedy_markov = True

    def __init__(self, shell, draft_config, *, cublas_op=None):
        super().__init__(shell, draft_config, cublas_op=cublas_op)
        self._fused_kv_a = None
        self._fused_kv_norm = None
        self._kv_stream = None
        self._kv_fork = None
        self._kv_join = None
        self._raw_base_logits_for_greedy = False

    def _ensure_kv_stream(self, device: torch.device) -> None:
        if self._kv_stream is None or self._kv_stream.device != device:
            self._kv_stream = torch.cuda.Stream(device=device)
            self._kv_fork = torch.cuda.Event()
            self._kv_join = torch.cuda.Event()

    def logits_processor(self, hidden, lm_head, attn_metadata, gather):
        if gather and lm_head is getattr(self._shell, "lm_head", None) and callable(lm_head):
            if self._raw_base_logits_for_greedy:
                return lm_head(hidden)
            return _capped_logits(self._shell, hidden)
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
                    w13=w[prefix + "w13"].t(),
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

    def embed_draft_block(self, anchors, block_size):
        weight = self.core.w["embed"]
        masks = self.core.w["draft_mask"]
        if anchors.is_cuda:
            return triton_embed_draft_block(anchors, weight, masks, block_size)
        return triton_embed_draft_block.reference(anchors, weight, masks, block_size)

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
        for i, layer in enumerate(self._layers):
            kv = cublas_mm(projected_hidden, layer.kv_a, None, None)
            triton_latent_tail(
                kv,
                layer.kv_norm.view(1, core.kv_lora),
                core.eps,
                positions,
                self._rope.indexer,
                out[:, i],
            )
        return out, None

    def apply_markov_chain_logits(
        self,
        base_logits,
        first_prev_tokens,
        *,
        argmax_fn=None,
        vocab_slice=None,
        hidden_states,
    ):
        if not base_logits.is_cuda:
            del argmax_fn
            assert vocab_slice is None, vocab_slice
            return super().apply_markov_chain_logits(
                base_logits,
                first_prev_tokens,
                hidden_states=hidden_states,
            )
        del argmax_fn
        assert vocab_slice is None, vocab_slice
        w = self.core.w
        output = w["draft_markov_output"]
        previous = first_prev_tokens.long()
        state = None
        softcap = self._shell.softcap if base_logits.dtype == torch.bfloat16 else None
        refined = torch.empty(base_logits.shape, dtype=torch.float32, device=base_logits.device)
        for i in range(base_logits.shape[1]):
            joint = cublas_mm(
                triton_markov_input(
                    previous, w["draft_markov_embedding"], state, hidden_states[:, i]
                ),
                w["draft_joint"].t(),
                w["draft_joint_bias"],
                None,
            )
            state, emitted = triton_markov_gate(joint, state)
            bias = cublas_mm(emitted, output.t(), None, None)
            previous = triton_markov_logits(base_logits[:, i], bias, refined[:, i], softcap=softcap)
        return refined

    def apply_markov_chain_greedy(
        self,
        base_logits,
        first_prev_tokens,
        *,
        hidden_states,
    ):
        """Return greedy Markov draft tokens ``[num_gens, K]`` without full-vocab logit copy."""
        w = self.core.w
        output = w["draft_markov_output"]
        previous = first_prev_tokens.long()
        state = None
        softcap = self._shell.softcap if base_logits.dtype == torch.bfloat16 else None
        steps = []
        for i in range(base_logits.shape[1]):
            joint = cublas_mm(
                triton_markov_input(
                    previous, w["draft_markov_embedding"], state, hidden_states[:, i]
                ),
                w["draft_joint"].t(),
                w["draft_joint_bias"],
                None,
            )
            state, emitted = triton_markov_gate(joint, state)
            bias = cublas_mm(emitted, output.t(), None, None)
            previous = triton_markov_logits(base_logits[:, i], bias, None, softcap=softcap)
            steps.append(previous)
        return torch.stack(steps, dim=1)


class ModelingV2MistralLarge4Nvfp4Sm103Dep(
    DecoderModelForCausalLM[MistralLarge4DepModelingV2, PretrainedConfig]
):
    runtime_hooks = RuntimeHooks(kv_cache_manager_cls=MistralLarge4CacheManager)

    @classmethod
    def check_deployment(
        cls,
        model_config: ModelConfig,
        llm_args: Optional[TorchLlmArgs],
        compute_capability: Tuple[int, int],
    ) -> None:
        _check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep", model_config, llm_args, compute_capability
        )

    def __init__(self, model_config: ModelConfig):
        cfg = model_config.pretrained_config
        super().__init__(
            MistralLarge4DepModelingV2(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        self.softcap = float(cfg.softmax_tanh_gating)
        self.runtime_hooks = build_dep_runtime_hooks(
            model_config.mapping,
            use_cuda_graph=model_config.use_cuda_graph,
            enable_attention_dp=model_config.mapping.enable_attention_dp,
            allow_sparse_handoff=True,
            perf_hooks=True,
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
        if self.spec_config is not None:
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
            self.draft_model = DraftModel(self, self.draft_config)
            self.spec_worker = MistralLarge4DSparkWorker(
                self.spec_config,
                model_config.mapping,
                use_separate_draft_kv_cache=True,
            )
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
        if callable(self.lm_head):
            logits = _capped_logits(self, gathered_hidden)
        else:
            logits = tanh_softcap(
                self.logits_processor(gathered_hidden, self.lm_head, attn_metadata, True),
                self.softcap,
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
