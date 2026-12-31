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
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import step_contract_enabled
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (
    flashinfer_silu_and_mul,
)
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
    fp4_block_scale_moe_runner,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark.sm103_draft import (
    Sm103TpDraftModel as DraftModel,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark.sm103_draft import (
    _sm103_dspark_block,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark.vp_markov import (
    SoftcapVocabParallelHead,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark.worker import (
    MistralLarge4DSparkWorker,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.activation.tanh_softcap import (
    tanh_softcap,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.convert_req_index_to_global import (  # noqa: E501
    convert_req_index_to_global,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_ds_mla_sparse_decode import (  # noqa: E501
    build as build_ds_mla_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_ds_mla_sparse_decode import (  # noqa: E501
    cute_dsl_ds_mla_sparse_decode,
    cute_dsl_ds_mla_sparse_decode_vup,
    supports_fused_vup,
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
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    build as build_ix_topk_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    cute_dsl_radix_topk_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ds_mla_dequant_gather import (
    ds_mla_dequant_gather,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ds_mla_rope_append import (
    ds_mla_rope_append,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fast_attention_helpers import (  # noqa: E501
    TWO_STREAM_OVERLAP,
    ctx_idx_offset,
    effective_gen_col_width,
    optimal_gvr_prefill_tile,
    run_decode_topk_varlen,
    should_bypass_ctx_workspace,
    should_use_tp4_a2a_64h,
    should_use_tp4_seq_split_decode,
    try_strided_indexer_k_cache_update,
    warmup_decode_topk_varlen,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_decode import (
    flash_mla_sparse_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_prefill import (
    flash_mla_sparse_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fp8_mqa_logits import (
    fp8_mqa_logits,
    mqa_logits_schedule,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fused_kv_norm_rope_append import (  # noqa: E501
    fused_kv_norm_rope_append,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.indexer_k_cache_gather_op import (  # noqa: E501
    indexer_k_cache_gather_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.indexer_topk_decode import (
    indexer_topk_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_indexer_q_side_fused import (  # noqa: E501
    ssmax_indexer_q_side_fused,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_scaling_fused_q import (
    ssmax_scaling_fused_q,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.cute_dsl_allreduce_add_rmsnorm import (  # noqa: E501
    ONE_SHOT_ROWS,
    allreduce_add2_rmsnorm,
    allreduce_add_rmsnorm_nvfp4,
    cute_dsl_allreduce_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.cute_dsl_allreduce_add_rmsnorm import (  # noqa: E501
    build_workspace as build_lamport_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.symm_attn_comm import (
    SymmAttnCommWorkspace,
    build_symm_attn_comm_workspace,
    symm_attn_a2a_o_from_64h,
    symm_attn_a2a_q_to_64h,
    symm_attn_allgather_u32,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (
    fp8_prequantized_swap_ab_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fused_fp8_quant_gemv import (
    fused_fp8_quant_gemv,
    precompile_winning_fp8_gemv_sm103,
    should_use_fused_fp8_gemv,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.low_m_cublas_mm import (
    low_m_cublas_mm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.ml4_persistent_moe import (
    Tp4MoeDispatcher,
    build_tp4_moe_dispatcher,
    fused_fp8_shared_expert_low_m_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.renorm_moe_routing_op import (
    renorm_moe_routing_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.norm.layer_norm import layer_norm
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fused_epilogue_fp8_quant import (  # noqa: E501
    layer_norm_fp8_quant,
    silu_and_mul_fp8_quant,
    warm_fused_epilogue_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.runtime_hooks import (
    build_tp_runtime_hooks,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor.guided_decoder import CapturableGuidedDecoder
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata
from tensorrt_llm.flash_mla import get_mla_metadata
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

from ..common import (
    _CTX_DECODE_ROWS,
    _FLASH_MLA_HEADS,
    _LATENT_LAYOUT,
    _MOE_ACT_SWIGLU,
    _MOE_ROUTING_METHOD,
    _NVFP4_SF_LINEAR,
    _NVFP4_SF_VEC,
    _TOPK_DECODE_COLUMNS,
    _ctx_host_offsets,
    _ctx_kv_offsets,
    _ctx_workspace_rows,
    _indexer_blocks,
    _moe_scalars,
    _prefill_logits_budget,
    _rope_tables,
    _step_common,
)
from ..deployment import check_deployment as _check_deployment
from ..vision import VisionTower, _image_rows, _splice_image_rows
from . import weights as _weights

# fp8_mqa_logits allocates a `[q_rows, kv_rows]` fp32 score matrix per call; the context
# queries are tiled to keep it under the engine's budget (`_prefill_logits_budget`). Context
# steps are not captured.
# capacity: fixed: the budget's ceiling, one 1 GiB fp32 tile (256 rows at 1048576 keys).
# Mainline's default reachable tile (2**31 logits) would take 8 GiB from the KV pool.
_PREFILL_LOGITS_CEILING = 1 << 28


def _layer_views(core: "MistralLarge4TpModelingV2") -> list[SimpleNamespace]:
    """Every layer's operands, as the views the entries read: GEMM operands transposed (`.t()`,
    the column-major `[K, N]` cuBLAS and the FP8 GEMM read), the FP8 scale storage transposed to
    the MN-major operand, `wkv_b` split into the absorption pair, and the NVFP4 MoE's call
    scalars (`_moe_scalars`). `next_norm` is the next layer's input norm, the final norm after
    the last layer. A sharer's absorption pair is its own `wkv_b`; its latent is its source's."""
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
                router_rm=w[p + "router"],
                fc1_w=w[p + "fc1_w"],
                fc1_s=w[p + "fc1_s"],
                fc2_w=w[p + "fc2_w"],
                fc2_s=w[p + "fc2_s"],
                **vars(_moe_scalars(w[p + "isc1"], w[p + "isc2"], w[p + "ws2_13"], w[p + "ws2_2"])),
            )
        v_b = kvb[hn:].reshape(heads, v_dim, kv_lora).contiguous()
        layers.append(
            SimpleNamespace(
                index=i,
                rope=not core.nope_layer[i],
                nope=nope,
                owner=owner,
                kv_source=core.kv_source[i],
                attn_norm=w[p + "attn_norm"],
                wq=w[p + "wq"],
                wq_s=w[p + "wq_s"].t(),
                ssmax_s=w[p + "ssmax_s"],
                ssmax_b=w[p + "ssmax_b"],
                wkv_a=w[p + "wkv_a"].t() if owner else None,
                kv_norm=w[p + "kv_a_norm"] if owner else None,
                k_b=kvb[:hn].reshape(heads, nope, kv_lora),
                v_b=v_b,
                v_b_t=torch.transpose(v_b, 1, 2),
                wo=w[p + "wo"],
                wo_s=w[p + "wo_s"].t(),
                ffn_norm=w[p + "ffn_norm"],
                mlp_gu=w[p + "mlp_gu"],
                mlp_gu_s=w[p + "mlp_gu_s"].t(),
                mlp_dn=w[p + "mlp_dn"],
                mlp_dn_s=w[p + "mlp_dn_s"].t(),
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
        # The decode top-k's handle, built on the first step at a scorer width it serves.
        self._ix_topk = None
        self._lamport = None
        self._symm_attn_comm: Optional[SymmAttnCommWorkspace] = None
        self._attn_side_stream: Optional[torch.cuda.Stream] = None
        self._moe_dispatcher: Optional[Tp4MoeDispatcher] = None
        self._prefill = self._decode = None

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
        )
        # The selection gather's communicator flavor, as the engine's own collectives pick it:
        # the MPI session's, or the TP process group's when MPI is disabled.
        mapping = self.model_config.mapping
        self.tp_pg = mapping.tp_group_pg.boxed() if mpi_disabled() else None
        self._symm_attn_comm = build_symm_attn_comm_workspace(
            self.tp_rank,
            self.tp_size,
            max_rows=min(max(self.max_num_tokens, 8192), 32768),
        )
        self._attn_side_stream = torch.cuda.Stream(device=dev)
        self._moe_dispatcher = build_tp4_moe_dispatcher(self)
        if self.w["final_norm"].is_cuda:
            warm_fused_epilogue_fp8(dev)
            w0_wq = self.w["l0_wq"]
            w0_wo = self.w["l0_wo"]
            w0_gu = self.w["l0_mlp_gu"]
            w0_dn = self.w["l0_mlp_dn"]
            gemv_shapes = frozenset(
                {
                    (w0_wq.shape[0], w0_wq.shape[1]),
                    (w0_wo.shape[0], w0_wo.shape[1]),
                    (w0_gu.shape[0], w0_gu.shape[1]),
                }
            )
            swiglu_shapes = frozenset({(w0_dn.shape[0], w0_dn.shape[1])})
            streams = (
                (self._moe_dispatcher.side_stream,) if self._moe_dispatcher is not None else ()
            )
            precompile_winning_fp8_gemv_sm103(
                dev,
                gemv_shapes,
                swiglu_shapes=swiglu_shapes,
                max_num_tokens=self.max_num_tokens,
                streams=streams,
            )
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)

    def build_kernels(self, dev: int) -> None:
        """The rank-local derivations: the rope tables and the generation rows' sparse decode
        at this rank's heads."""
        self._rope = _rope_tables(
            self.model_config.pretrained_config,
            self.w["lerope_alpha"],
            self.rope_rows,
            self.w["final_norm"].dtype,
            self.w["final_norm"].device,
        )
        self._mla_decode = build_ds_mla_decode(dev, num_heads=self.heads)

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
        # The decode selector, by the scorer's column count: cute_dsl_radix_topk_decode's
        # handle (built once) at a width it serves, else none and the trtllm op selects.
        lo, hi = _TOPK_DECODE_COLUMNS
        if not (lo <= self._max_ctx_len <= hi):
            self._ix_topk = None
        elif self._ix_topk is None:
            self._ix_topk = build_ix_topk_decode(dev, next_n=1)
        # Both key-pool layouts: a launcher compiled for a contiguous view addresses a strided
        # one as if it were dense.
        if self._ix_k is None:
            self._ix_k = {
                contiguous: build_ix_k_cache(dev, is_neox=False, cache_contiguous=contiguous)
                for contiguous in (False, True)
            }
        if self.w["final_norm"].is_cuda:
            warmup_decode_topk_varlen(
                self.idx_topk,
                self._max_ctx_len,
                max_batch_size=min(int(getattr(md, "max_num_requests", 32) or 32), 64),
                max_num_tokens=int(md.max_num_tokens or 16384),
                tp_size=self.tp_size,
            )
        self._derived_for = md.kv_cache_manager

    def _select_target(self, attn_metadata) -> "PrefillTarget | DecodeTarget":
        """Which target runs this step: one host-side integer read. A mixed batch goes to
        prefill, so prefill is the general case and decode the specialization that may assume
        it has no context rows."""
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
        self._moe_dispatcher = core._moe_dispatcher
        self._symm_attn_comm = core._symm_attn_comm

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
        """`x @ w.T`: fused tcgen05 GEMV on verified SM103 winning shapes, else DeepGEMM."""
        if (
            x.is_cuda
            and x.is_contiguous()
            and should_use_fused_fp8_gemv(x.shape[0], w.shape[0], w.shape[1])
        ):
            return fused_fp8_quant_gemv(x, w, w_s)
        codes, scale = fp8_quantize_1x128_packed_ue8m0(x)
        return fp8_prequantized_swap_ab_gemm(codes, scale, w, w_s, torch.bfloat16, True)

    def _latent(self, x, L, nope_lat):
        """`[RMSNorm(c_kv) | k_pe]`, 576 wide: a RoPE owner's kv_a row, normalized in place; a
        NoPE owner's 512-wide latent normalized into `nope_lat`, whose rope key stays zero."""
        core = self.core
        kv = low_m_cublas_mm(x, L.wkv_a)
        if L.rope:
            c_kv = kv[:, : core.kv_lora]
            flashinfer_rmsnorm(c_kv, L.kv_norm, core.eps, out=c_kv)
            return kv
        flashinfer_rmsnorm(kv, L.kv_norm, core.eps, out=nope_lat[:, : core.kv_lora])
        return nope_lat

    @staticmethod
    def _q_split_is_co_sharded(q_split, tc: int, tp_rank: int, tp_size: int) -> bool:
        if q_split is None or tp_size != 4 or (tc % 4) != 0:
            return False
        q_begin, q_end, q_sizes = q_split
        q_r = tc // 4
        return q_begin == tp_rank * q_r and q_end == q_begin + q_r and list(q_sizes) == [q_r] * 4

    def _indexer_q_side(self, x_s, pos_s, kw_w_s, ix, table):
        core = self.core
        n = x_s.shape[0]
        if x_s.is_cuda and n > 64 and x_s.is_contiguous() and x_s.shape[1] == 6144:
            q_codes, q_sc = layer_norm_fp8_quant(x_s, ix.q_norm_w, ix.q_norm_b, core.idx_eps)
            q = torch.reshape(
                fp8_prequantized_swap_ab_gemm(
                    q_codes, q_sc, ix.wq_b, ix.wq_b_s, torch.bfloat16, True
                ),
                [n, core.idx_heads, -1],
            )
        else:
            qn = layer_norm(x_s, ix.q_norm_w, ix.q_norm_b, core.idx_eps)
            q = torch.reshape(self._linear_fp8(qn, ix.wq_b, ix.wq_b_s), [n, core.idx_heads, -1])
        q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
        weights = torch.empty([n, core.idx_heads], dtype=torch.float32, device=x_s.device)
        return ssmax_indexer_q_side_fused(
            q, pos_s, ix.ssmax_s, ix.ssmax_b, table, kw_w_s, core.idx_weight_scale, q_fp8, weights
        )

    def _indexer(self, step, x, pos, L, topk_buf, tc: int, skip_ctx: bool, skip_gen: bool, s=None):
        """Append this step's keys to the layer's key pool; select `index_topk` positions per
        row into `topk_buf` for the rows whose phase the engine did not skip."""
        core = self.core
        ix = L.indexer
        rows = x.shape[0]
        table = core._rope.indexer if ix.rope else core._rope.identity
        kw = low_m_cublas_mm(x, ix.wk_wp)
        k_pool = step["ix_pools"][L.index]
        if not try_strided_indexer_k_cache_update(
            kw,
            ix.k_norm_w,
            ix.k_norm_b,
            pos,
            table,
            k_pool,
            step["slot_mapping_fp8"],
            step["slot_mapping_scale"],
            rows,
            is_neox=False,
        ):
            k = kw[:, : core.idx_dim].contiguous()
            k_pool = cute_dsl_indexer_k_cache_update(
                k, ix.k_norm_w, ix.k_norm_b, pos, table.view(-1, 2, core.rope_dim // 2), k_pool,
                step["slot_mapping_fp8"], step["slot_mapping_scale"], rows,
                is_neox=False, compiled=core._ix_k[k_pool.is_contiguous()],
                validate=not core._ix_k_checked,
            )  # fmt: skip
            core._ix_k_checked = True
        if skip_ctx and skip_gen:
            return
        use_r5_ctx = bool(s.use_r5_ctx) if s is not None else False
        shard_q = s.shard_q if s is not None else None
        q_split = step["indexer_prefill_q_split"]
        gen = rows - tc
        if shard_q is not None and q_split is None and tc and not skip_ctx:
            q_begin, q_end, _ = shard_q
            q_fp8_c, w_c = PrefillTarget._indexer_q_side(
                self,
                x[q_begin:q_end],
                pos[q_begin:q_end],
                kw[q_begin:q_end, core.idx_dim :],
                ix,
                table,
            )
            self._select_ctx(step, k_pool, q_fp8_c, w_c, topk_buf, q_lo=q_begin, q_hi=q_end)
            if not use_r5_ctx and self._symm_attn_comm is not None:
                symm_attn_allgather_u32(
                    topk_buf[q_begin:q_end], topk_buf[:tc], self._symm_attn_comm
                )
            if gen and not skip_gen:
                q_fp8_g, w_g = PrefillTarget._indexer_q_side(
                    self, x[tc:], pos[tc:], kw[tc:, core.idx_dim :], ix, table
                )
            else:
                q_fp8_g = w_g = None
        else:
            q_fp8, weights = PrefillTarget._indexer_q_side(
                self, x, pos, kw[:, core.idx_dim :], ix, table
            )
            if tc and not skip_ctx:
                self._select_ctx(step, k_pool, q_fp8, weights, topk_buf)
                if q_split is not None:
                    q_begin, q_end, q_sizes = q_split
                    if use_r5_ctx and self._q_split_is_co_sharded(
                        q_split, tc, core.tp_rank, core.tp_size
                    ):
                        pass
                    elif (
                        self._symm_attn_comm is not None
                        and len(set(q_sizes)) == 1
                        and self._symm_attn_comm.can_fit_rows(tc)
                    ):
                        symm_attn_allgather_u32(
                            topk_buf[q_begin:q_end], topk_buf[:tc], self._symm_attn_comm
                        )
                    else:
                        topk_buf[:tc].copy_(
                            allgather(topk_buf[q_begin:q_end], q_sizes, core.tp_group, core.tp_pg)
                        )
            q_fp8_g = q_fp8[tc:] if gen and not skip_gen else None
            w_g = weights[tc:] if gen and not skip_gen else None
        if q_fp8_g is not None and w_g is not None:
            ctx = step["num_contexts"]
            num_gens = step["num_seqs"] - ctx
            assert gen % num_gens == 0, (gen, num_gens)
            next_n = gen // num_gens
            kv_lens = step["kv_lens_cuda"][ctx : ctx + num_gens]
            col_width = effective_gen_col_width(step, ctx, num_gens, core._max_ctx_len)
            logits = cute_dsl_fp8_paged_mqa_logits(
                torch.reshape(q_fp8_g, [num_gens, next_n, core.idx_heads, core.idx_dim]),
                k_pool,
                w_g,
                kv_lens,
                step["indexer_k_cache_block_offsets"][ctx : ctx + num_gens],
                step["scheduler_metadata_buffer"],
                col_width,
            )
            if not run_decode_topk_varlen(logits, kv_lens, topk_buf[tc:], next_n, col_width):
                if next_n != 1 or core._ix_topk is None:
                    indexer_topk_decode(
                        logits, kv_lens, topk_buf[tc:], next_n, core.idx_topk, 1,
                        step["radix_aux_indices"], step["radix_aux_logits"],
                    )  # fmt: skip
                else:
                    cute_dsl_radix_topk_decode(
                        logits, kv_lens, topk_buf[tc:], next_n=1, compiled=core._ix_topk
                    )

    def _ix_plan(
        self, step, heads: int, *, q_lo: int = 0, q_hi: int | None = None
    ) -> list[SimpleNamespace]:
        """The step's indexer scoring plan, with SM-wave-aligned tile widths."""
        core = self.core
        hi_limit = step["num_ctx_tokens"] if q_hi is None else q_hi
        plan = []
        for block in step["indexer_blocks"]:
            n_k = block.k_token_end - block.k_token_start
            lo_b = max(block.token_start, q_lo)
            hi_b = min(block.token_end, hi_limit)
            if hi_b <= lo_b:
                continue
            tiles = []
            if n_k > 0:
                tile = optimal_gvr_prefill_tile(hi_b - lo_b, n_k, core.prefill_logits_budget)
                for lo in range(lo_b, hi_b, tile):
                    hi = min(lo + tile, hi_b)
                    ks = block.cu_seqlen_ks[lo - block.token_start : hi - block.token_start]
                    ke = block.cu_seqlen_ke[lo - block.token_start : hi - block.token_start]
                    tiles.append((lo, hi, ks, ke, mqa_logits_schedule(ks, ke, n_k, heads)))
            plan.append(
                SimpleNamespace(
                    token_start=lo_b,
                    token_end=hi_b,
                    k_token_start=block.k_token_start,
                    n_k=n_k,
                    tiles=tiles,
                )
            )
        return plan

    def _select_ctx(
        self, step, k_pool, q_fp8, weights, topk_buf, *, q_lo: int = 0, q_hi: int | None = None
    ) -> None:
        """Select `index_topk` positions, window-local, for each context row this rank scores."""
        core = self.core
        plan = step.get("ix_plan")
        if plan is None:
            plan = step["ix_plan"] = self._ix_plan(step, q_fp8.shape[1], q_lo=q_lo, q_hi=q_hi)
        if self._gvr_ws is None:
            self._gvr_ws = gvr_workspace(q_fp8.device)
            t0 = time.monotonic()
            calls = gvr_warmup(
                core.idx_topk, core._max_ctx_len, core.prefill_logits_budget, q_fp8.device,
                self._gvr_ws,
            )  # fmt: skip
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
                    q_fp8[lo - q_lo : hi - q_lo],
                    (ck, cs),
                    weights[lo - q_lo : hi - q_lo],
                    ks,
                    ke,
                    schedule_meta=schedule,
                )
                cute_dsl_gvr_topk_prefill(
                    logits, ks, ke, topk_buf[lo:hi], core.idx_topk, self._gvr_ws
                )
                del logits

    def _attn_ctx(
        self, step, L, fused_q, lat_out, req_idx, topk_buf, ctx, s, *, allow_view: bool = False
    ):
        """Sparse MLA over context rows into ``lat_out``, selecting TP4 64h A2A or paged direct."""
        core = self.core
        tc = fused_q.shape[0]
        src = L.kv_source
        has_kept = src in ctx.ws
        is_shared_src = core.shared_source[src] and ctx.kept is not None
        use_paged_direct = (ctx.ws_buf is None) or should_bypass_ctx_workspace(
            tc,
            ctx.n_kv,
            is_tp4=(core.tp_size == 4),
            is_shared_source=is_shared_src,
            has_kept_ws=has_kept,
            ws_max_rows=ctx.held,
        )
        symm = self._symm_attn_comm
        if s.use_r5_ctx and symm is not None:
            q_r = tc // core.tp_size
            r_lo = core.tp_rank * q_r
            r_hi = r_lo + q_r
            q64 = symm_attn_a2a_q_to_64h(fused_q[:, : core.heads], symm)
            lat64 = s.lat64_ctx
            if use_paged_direct:
                slots = convert_req_index_to_global(
                    req_idx[r_lo:r_hi], step["block_table"], topk_buf[r_lo:r_hi],
                    step["tokens_per_block"], core.idx_topk, core._stride_factor,
                    core._pool_row[src],
                )  # fmt: skip
                for lo, hi in ctx.sub_batches_r5:
                    assert hi - lo <= _CTX_DECODE_ROWS, (lo, hi)
                    sz = hi - lo
                    sched = ctx.sched_r5.get(sz)
                    if sched is None:
                        sched = ctx.sched_r5[sz] = get_mla_metadata()[0]
                    flash_mla_sparse_decode(
                        q64[lo:hi], step["latent_kv"], slots[lo:hi], sched,
                        core.softmax_scale, lat64[lo:hi],
                    )  # fmt: skip
            else:
                ws = ctx.ws.get(src)
                if ws is None:
                    keep = is_shared_src
                    ws = ds_mla_dequant_gather(
                        step["latent_pool"], core._pool_row[src], ctx.kv_req, ctx.kv_pos,
                        step["block_table"], ctx.kept if keep else ctx.ws_buf,
                    )  # fmt: skip
                    if keep:
                        ctx.ws[src] = ws
                idx = ctx_idx_offset(topk_buf[r_lo:r_hi], req_idx[r_lo:r_hi], ctx.ws_off, ctx.n_ctx)
                flash_mla_sparse_prefill(q64, ws, idx, core.softmax_scale, lat64)
            return symm_attn_a2a_o_from_64h(lat64, symm, lat_out)

        if use_paged_direct:
            slots = convert_req_index_to_global(
                req_idx[:tc], step["block_table"], topk_buf[:tc], step["tokens_per_block"],
                core.idx_topk, core._stride_factor, core._pool_row[src],
            )  # fmt: skip
            for lo, hi in ctx.sub_batches:
                assert hi - lo <= _CTX_DECODE_ROWS, (lo, hi)
                sz = hi - lo
                sched = ctx.sched.get(sz)
                if sched is None:
                    sched = ctx.sched[sz] = get_mla_metadata()[0]
                flash_mla_sparse_decode(
                    fused_q[lo:hi], step["latent_kv"], slots[lo:hi], sched,
                    core.softmax_scale, lat_out[lo:hi],
                )  # fmt: skip
            return lat_out
        ws = ctx.ws.get(src)
        if ws is None:
            keep = is_shared_src
            ws = ds_mla_dequant_gather(
                step["latent_pool"], core._pool_row[src], ctx.kv_req, ctx.kv_pos,
                step["block_table"], ctx.kept if keep else ctx.ws_buf,
            )  # fmt: skip
            if keep:
                ctx.ws[src] = ws
        idx = ctx_idx_offset(topk_buf[:tc], req_idx[:tc], ctx.ws_off, ctx.n_ctx)
        if allow_view:
            return flash_mla_sparse_prefill(fused_q, ws, idx, core.softmax_scale, None)[
                :, : core.heads
            ]
        return flash_mla_sparse_prefill(fused_q, ws, idx, core.softmax_scale, lat_out)

    def _attn_gen(self, step, L, fused_q, lat_out, slots, sched=None):
        """Sparse MLA over the generation rows behind the context rows into `lat_out`."""
        del sched
        core = self.core
        cute_dsl_ds_mla_sparse_decode(
            fused_q, step["latent_kv"], slots, core.softmax_scale, lat_out,
            compiled=core._mla_decode,
        )  # fmt: skip

    def _dense_mlp(self, o, L):
        low_m_max = 128 if L.mlp_dn.shape[1] >= 4096 else 64
        if o.is_cuda and o.shape[0] <= low_m_max and o.is_contiguous():
            return fused_fp8_shared_expert_low_m_op(o, L.mlp_gu, L.mlp_gu_s, L.mlp_dn, L.mlp_dn_s)
        gu = self._linear_fp8(o, L.mlp_gu, L.mlp_gu_s)
        if o.is_cuda and L.mlp_dn.shape[1] % 512 == 0 and gu.is_contiguous():
            aq, as_ = silu_and_mul_fp8_quant(gu)
            return fp8_prequantized_swap_ab_gemm(
                aq, as_, L.mlp_dn, L.mlp_dn_s, torch.bfloat16, True
            )
        act = flashinfer_silu_and_mul(gu)
        return self._linear_fp8(act, L.mlp_dn, L.mlp_dn_s)

    def _mlp(self, o, L, *, xq: torch.Tensor | None = None, xs: torch.Tensor | None = None):
        core = self.core
        shared = self._dense_mlp(o, L)
        m = L.moe
        if m is None:
            return shared
        logits = cublas_mm(o, m.router, None, torch.float32)
        ids, weights = renorm_moe_routing_op(logits, core.topk, torch.bfloat16)
        if xq is None or xs is None:
            xq, xs = fp4_quantize(o, m.gscale, _NVFP4_SF_VEC, False, _NVFP4_SF_LINEAR)
        routed = fp4_block_scale_moe_runner(
            None, None, xq, xs.reshape(-1).view(torch.float8_e4m3fn), m.fc1_w, m.fc1_s, None, None,
            None, None, m.fc2_w, m.fc2_s, None, m.out1, m.out1_gate, m.out2, core.num_experts,
            core.topk, None, None, core.moe_inter, core.expert_offset, core.local_experts, None,
            _MOE_ROUTING_METHOD, True, _MOE_ACT_SWIGLU, topk_weights=weights, topk_ids=ids,
            tune_max_num_tokens=core.max_num_tokens,
        )[0]  # fmt: skip
        return routed, shared

    def _topk_buf(self, step, rows: int, tc: int, skip_ctx: bool, skip_gen: bool):
        """Where this step's selections land, request-local positions."""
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
        assert rows == step["num_tokens"], (rows, step["num_tokens"])
        tc = step["num_ctx_tokens"]
        gen = rows - tc
        skip_ctx = step["skip_ctx"]
        skip_gen = step["skip_gen"] if gen else True
        pos = torch.reshape(position_ids, [-1])
        req_idx = step["req_idx_per_token"][:rows]
        topk_buf = self._topk_buf(step, rows, tc, skip_ctx, skip_gen)
        symm = self._symm_attn_comm
        q_split = step["indexer_prefill_q_split"]
        shard_q = None
        if (
            tc >= 208
            and (tc % 4) == 0
            and core.tp_size == 4
            and symm is not None
            and symm.can_fit_rows(tc)
        ):
            if self._q_split_is_co_sharded(q_split, tc, core.tp_rank, core.tp_size):
                shard_q = q_split
            elif q_split is None:
                q_r = tc // 4
                q_begin = core.tp_rank * q_r
                shard_q = (q_begin, q_begin + q_r, [q_r] * 4)
        use_r5_ctx = bool(
            tc
            and (tc % 4) == 0
            and (step["skip_ctx"] or shard_q is not None)
            and should_use_tp4_a2a_64h(tc, is_prefill=True, symm_comm=symm)
        )
        scratch = self._scratch(rows, tc, h.dtype, dev, use_r5_ctx=use_r5_ctx, shard_q=shard_q)
        ctx = self._ctx_workspace(step, tc, dev, use_r5_ctx=use_r5_ctx) if tc else None

        x = flashinfer_rmsnorm(h, self._norm0, core.eps)
        residual = h
        spec_metadata = kwargs.get("spec_metadata")
        use_nvfp4_ar = core._lamport is not None and rows <= ONE_SHOT_ROWS
        for layer_idx, L in enumerate(self._layers):
            attn_out = self._attention(
                step, L, x, pos, req_idx, topk_buf, scratch, ctx, tc, skip_ctx, skip_gen
            )
            partial = self._linear_fp8(attn_out, L.wo, L.wo_s)
            if L.moe is None:
                o = cute_dsl_allreduce_add_rmsnorm(
                    partial, residual, L.ffn_norm, torch.empty_like(partial), core._lamport
                )
                mlp = self._dense_mlp(o, L)
                x = cute_dsl_allreduce_add_rmsnorm(
                    mlp, residual, L.next_norm, torch.empty_like(mlp), core._lamport
                )
            elif self._moe_dispatcher is not None:
                if 2 <= rows <= 32:
                    o = cute_dsl_allreduce_add_rmsnorm(
                        partial, residual, L.ffn_norm, torch.empty_like(partial), core._lamport
                    )
                    x = self._moe_dispatcher.run_moe_and_ar(o, residual, L)
                elif use_nvfp4_ar:
                    o, xq, xs = allreduce_add_rmsnorm_nvfp4(
                        partial, residual, L.ffn_norm, L.moe.gscale, core._lamport
                    )
                    x = self._moe_dispatcher.run_moe_and_ar(o, residual, L, xq=xq, xs=xs)
                else:
                    o = cute_dsl_allreduce_add_rmsnorm(
                        partial, residual, L.ffn_norm, torch.empty_like(partial), core._lamport
                    )
                    x = self._moe_dispatcher.run_moe_and_ar(o, residual, L)
            else:
                if use_nvfp4_ar:
                    o, xq, xs = allreduce_add_rmsnorm_nvfp4(
                        partial, residual, L.ffn_norm, L.moe.gscale, core._lamport
                    )
                else:
                    o = cute_dsl_allreduce_add_rmsnorm(
                        partial, residual, L.ffn_norm, torch.empty_like(partial), core._lamport
                    )
                    xq = xs = None
                routed, shared = self._mlp(o, L, xq=xq, xs=xs)
                x = allreduce_add2_rmsnorm(
                    routed, shared, residual, L.next_norm, torch.empty_like(shared), core._lamport
                )
            if spec_metadata is not None:
                spec_metadata.maybe_capture_hidden_states(layer_idx, residual)
        return x

    def _scratch(
        self, rows: int, tc: int, dtype, dev, *, use_r5_ctx: bool = False, shard_q=None
    ) -> SimpleNamespace:
        """Per-step scratch every layer rewrites in turn."""
        core = self.core
        bf16 = dict(dtype=dtype, device=dev)
        fused_q = (
            torch.empty([rows, core.heads, core.lat_dim], **bf16)
            if (use_r5_ctx and rows == tc)
            else torch.zeros([rows, _FLASH_MLA_HEADS, core.lat_dim], **bf16)
        )
        return SimpleNamespace(
            attn_out=torch.empty([rows, core.heads * core.v_dim], **bf16),
            fused_q=fused_q,
            lat_out=torch.empty([rows, core.heads, core.kv_lora], **bf16),
            lat64_ctx=(
                torch.empty([tc // core.tp_size, _FLASH_MLA_HEADS, core.kv_lora], **bf16)
                if use_r5_ctx
                else None
            ),
            use_r5_ctx=use_r5_ctx,
            shard_q=shard_q,
            nope_lat=torch.zeros([rows, core.lat_dim], **bf16),
            sched=None,
        )

    def _ctx_workspace(self, step, tc: int, dev, *, use_r5_ctx: bool = False) -> SimpleNamespace:
        """The context rows' path and bounded workspace for the step."""
        n_kv = step["ctx_cached_tokens"] + step["num_ctx_tokens"]
        if self._ws_buf is None:
            self._ws_buf = torch.empty(
                [self.core.ctx_workspace_rows, self.core.lat_dim], dtype=torch.bfloat16, device=dev
            )
            logger.info(
                f"modeling_v2 Mistral Large 4 NVFP4: context workspace held, {self._ws_buf.shape[0]} "
                f"rows x {self.core.lat_dim} bf16 ({self._ws_buf.nbytes / 2**20:.0f} MiB)"
            )
        held = self._ws_buf.shape[0]
        bounds = [(lo, min(lo + _CTX_DECODE_ROWS, tc)) for lo in range(0, tc, _CTX_DECODE_ROWS)]
        q_r = tc // self.core.tp_size if use_r5_ctx else tc
        bounds_r5 = [
            (lo, min(lo + _CTX_DECODE_ROWS, q_r)) for lo in range(0, q_r, _CTX_DECODE_ROWS)
        ]
        if n_kv > held:
            logger.debug(
                f"modeling_v2 Mistral Large 4 NVFP4: context KV {n_kv} past the held {held} rows: "
                f"decode path, {len(bounds)} sub-batches"
            )
            return SimpleNamespace(
                ws_buf=None,
                kept=None,
                ws={},
                n_kv=n_kv,
                held=held,
                n_ctx=step["num_contexts"],
                sub_batches=bounds,
                sched={},
                sub_batches_r5=bounds_r5,
                sched_r5={},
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
            ws_off=cu[:-1],
            ws_buf=self._ws_buf[:n_kv],
            kept=self._ws_buf[n_kv : 2 * n_kv] if keep else None,
            ws={},
            n_kv=n_kv,
            held=held,
            n_ctx=ctx,
            sub_batches=bounds,
            sched={},
            sub_batches_r5=bounds_r5,
            sched_r5={},
        )

    def _attention(self, step, L, x, pos, req_idx, topk_buf, s, ctx, tc, skip_ctx, skip_gen):
        core = self.core
        rows = x.shape[0]
        q = self._linear_fp8(x, L.wq, L.wq_s)
        q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
        fq = s.fused_q[:, : core.heads]
        ssmax_scaling_fused_q(q3, pos, L.ssmax_s, L.ssmax_b, q3, fq[..., core.kv_lora :], L.rope)
        if L.indexer is not None:
            self._indexer(step, x, pos, L, topk_buf, tc, skip_ctx, skip_gen, s=s)
        bmm_out(
            torch.transpose(q3[..., : L.nope], 0, 1), L.k_b,
            torch.transpose(fq[..., : core.kv_lora], 0, 1),
        )  # fmt: skip
        if L.owner:
            ds_mla_rope_append(
                self._latent(x, L, s.nope_lat), fq, pos, core._rope.indexer, req_idx,
                step["block_table"], step["latent_pool"], core._pool_row[L.index], L.rope,
            )  # fmt: skip
        if tc == rows and not s.use_r5_ctx:
            lat = self._attn_ctx(
                step, L, s.fused_q[:tc], s.lat_out[:tc], req_idx, topk_buf, ctx, s, allow_view=True
            )
            bmm_out(
                torch.transpose(lat, 0, 1),
                L.v_b_t,
                torch.transpose(torch.reshape(s.attn_out, [rows, core.heads, core.v_dim]), 0, 1),
            )
            return s.attn_out
        if tc:
            self._attn_ctx(step, L, s.fused_q[:tc], s.lat_out[:tc], req_idx, topk_buf, ctx, s)
        if rows > tc:
            slots = convert_req_index_to_global(
                req_idx[tc:], step["block_table"], topk_buf[tc:], step["tokens_per_block"],
                core.idx_topk, core._stride_factor, core._pool_row[L.kv_source],
            )  # fmt: skip
            self._attn_gen(step, L, s.fused_q[tc:], s.lat_out[tc:], slots, s.sched)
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
        if noise_embedding.is_cuda and ctx_page_table is not None:
            return _sm103_dspark_block(
                self.core,
                draft,
                noise_embedding,
                query_positions,
                num_ctx_per_req,
                ctx_cache_batch_idx,
                ctx_kv_cache,
                ctx_page_table,
                is_tp=True,
            )
        # Only the worker's fused paged-latent preparation places the block
        # (block_placement), and a drafter with embed_draft_block does not take
        # it; this decode reads its context window through ctx_page_table.
        del block_placement
        draft._build_fused_kv_buffers()
        draft._ensure_rope()
        core = self.core
        batch, block, hidden = noise_embedding.shape
        rows = batch * block
        # Gather a bounded window, not every page in the configured context.
        # Invalid padding slots are masked even if their pages are allocated.
        lengths = num_ctx_per_req[:batch].long()
        offsets = torch.arange(draft.window, device=noise_embedding.device)
        positions = (lengths - draft.window).clamp_min(0)[:, None] + offsets[None, :]
        valid = positions < lengths[:, None]
        slots = ctx_cache_batch_idx.long()
        if ctx_page_table is not None:
            page_size = ctx_kv_cache[0].shape[-2]
            table = ctx_page_table.index_select(0, slots).long()
            safe_positions = positions.clamp(max=table.shape[1] * page_size - 1)
            pages = table.gather(1, safe_positions // page_size).clamp_min(0)
            page_offsets = safe_positions % page_size
        else:
            safe_positions = positions.clamp(max=ctx_k_cache.shape[2] - 1)
        key_valid = torch.cat(
            (valid, torch.ones(batch, block, dtype=torch.bool, device=valid.device)), dim=1
        )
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
        residual = noise_embedding.reshape(rows, hidden).clone()
        normalized = torch.empty_like(residual)
        x = flashinfer_rmsnorm(residual, draft._layers[0].attn_norm, core.eps)
        for i, layer in enumerate(draft._layers):
            q = cublas_mm(x, layer.q, None, None).view(batch, block, core.heads, core.qk_dim)
            bmm_out(
                q[..., : core.nope].reshape(rows, core.heads, core.nope).transpose(0, 1),
                layer.k_b,
                query[..., : core.kv_lora].view(rows, core.heads, core.kv_lora).transpose(0, 1),
            )
            query[..., core.kv_lora :].copy_(draft._rotate(q[..., core.nope :], query_positions))
            kv = cublas_mm(x, layer.kv_a, None, None)
            content = flashinfer_rmsnorm(
                kv[:, : core.kv_lora].contiguous(), layer.kv_norm, core.eps
            )
            block_kv = torch.cat(
                (
                    content.view(batch, block, core.kv_lora),
                    draft._rotate(
                        kv[:, core.kv_lora :].view(batch, block, core.rope_dim), query_positions
                    ),
                ),
                dim=-1,
            )
            if ctx_page_table is not None:
                context = ctx_kv_cache[i][:, 0, 0][pages, page_offsets]
            else:
                context = ctx_k_cache[slots[:, None], i, safe_positions, 0]
            # Zero masked values as well as scores: 0 * an uninitialized
            # NaN in the latent pool must not contaminate the weighted sum.
            context = context.masked_fill(~valid.unsqueeze(-1), 0)
            keys = torch.cat((context, block_kv), dim=1)
            scores = torch.einsum("bshd,btd->bsht", query, keys).float() * core.softmax_scale
            scores = scores.masked_fill(~key_valid[:, None, None, :], float("-inf"))
            probabilities = torch.softmax(scores, dim=-1).to(keys.dtype)
            latent = torch.einsum("bsht,btc->bshc", probabilities, keys[..., : core.kv_lora])
            bmm_out(
                latent.reshape(rows, core.heads, core.kv_lora).transpose(0, 1),
                layer.v_b.transpose(1, 2),
                values.transpose(0, 1),
            )
            partial = cublas_mm(values.reshape(rows, -1), layer.out, None, None)
            o = cute_dsl_allreduce_add_rmsnorm(
                partial, residual, layer.ffn_norm, normalized, core._lamport
            )
            gate = cublas_mm(o, layer.gate, None, None)
            up = cublas_mm(o, layer.up, None, None)
            activated = flashinfer_silu_and_mul(torch.cat((gate, up), dim=-1))
            mlp = cublas_mm(activated, layer.down, None, None)
            x = cute_dsl_allreduce_add_rmsnorm(
                mlp, residual, layer.next_norm, normalized, core._lamport
            )
        return x


class DecodeTarget:
    """Generation-only steps, including uniform DSpark verification blocks; graph captured."""

    def __init__(self, core: MistralLarge4TpModelingV2) -> None:
        """Take the per-layer views once, off the real weights. Everything an engine value
        fixes is read off `self.core` at the call."""
        self.core = core
        self._contract_pending = step_contract_enabled()
        self._layers = _layer_views(core)
        self._embed = core.w["embed"]
        self._norm0 = core.w["l0_attn_norm"]
        self._moe_dispatcher = core._moe_dispatcher
        self._symm_attn_comm = core._symm_attn_comm
        self._attn_side_stream = core._attn_side_stream
        dev = self._norm0.device
        self._num_sms = (
            torch.cuda.get_device_properties(dev).multi_processor_count if dev.type == "cuda" else 0
        )
        self._r3_sched = (
            torch.empty((self._num_sms + 1, 2), dtype=torch.int32, device=dev)
            if dev.type == "cuda"
            else None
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

    def _linear_fp8(self, x, w, w_s):
        """`x @ w.T`: fused tcgen05 GEMV on verified SM103 winning shapes, else DeepGEMM."""
        if (
            x.is_cuda
            and x.is_contiguous()
            and should_use_fused_fp8_gemv(x.shape[0], w.shape[0], w.shape[1])
        ):
            return fused_fp8_quant_gemv(x, w, w_s)
        codes, scale = fp8_quantize_1x128_packed_ue8m0(x)
        return fp8_prequantized_swap_ab_gemm(codes, scale, w, w_s, torch.bfloat16, True)

    def _latent(self, x, L, nope_lat):
        """`[RMSNorm(c_kv) | k_pe]`, 576 wide: a RoPE owner's kv_a row, normalized in place; a
        NoPE owner's 512-wide latent normalized into `nope_lat`, whose rope key stays zero."""
        core = self.core
        kv = low_m_cublas_mm(x, L.wkv_a)
        if L.rope:
            c_kv = kv[:, : core.kv_lora]
            flashinfer_rmsnorm(c_kv, L.kv_norm, core.eps, out=c_kv)
            return kv
        flashinfer_rmsnorm(kv, L.kv_norm, core.eps, out=nope_lat[:, : core.kv_lora])
        return nope_lat

    def _indexer(self, step, x, pos, L, topk_buf, skip_gen: bool, s=None):
        """Append this step's keys to the key pool; score and select Top-K decode keys."""
        core = self.core
        ix = L.indexer
        rows = x.shape[0]
        table = core._rope.indexer if ix.rope else core._rope.identity
        kw = low_m_cublas_mm(x, ix.wk_wp)
        k_pool = step["ix_pools"][L.index]
        if not try_strided_indexer_k_cache_update(
            kw,
            ix.k_norm_w,
            ix.k_norm_b,
            pos,
            table,
            k_pool,
            step["slot_mapping_fp8"],
            step["slot_mapping_scale"],
            rows,
            is_neox=False,
        ):
            k = kw[:, : core.idx_dim].contiguous()
            k_pool = cute_dsl_indexer_k_cache_update(
                k, ix.k_norm_w, ix.k_norm_b, pos, table.view(-1, 2, core.rope_dim // 2), k_pool,
                step["slot_mapping_fp8"], step["slot_mapping_scale"], rows,
                is_neox=False, compiled=core._ix_k[k_pool.is_contiguous()], validate=False,
            )  # fmt: skip
        if skip_gen:
            return
        num_gens = step["num_seqs"]
        next_n = rows // num_gens
        use_r3 = bool(s.use_r3) if s is not None else False
        use_r5_dec = bool(s.use_r5_dec) if s is not None else False
        if use_r3:
            b_r = num_gens // core.tp_size
            b_lo = core.tp_rank * b_r
            b_hi = b_lo + b_r
            r_lo = b_lo * next_n
            r_hi = b_hi * next_n
            x_q = x[r_lo:r_hi]
            pos_q = pos[r_lo:r_hi]
            kw_w = kw[r_lo:r_hi, core.idx_dim :]
            q_rows = r_hi - r_lo
            seq_cnt = b_r
            kv_lens = step["kv_lens_cuda"][b_lo:b_hi]
            blk_off = step["indexer_k_cache_block_offsets"][b_lo:b_hi]
            sched = s.r3_sched
            out_buf = topk_buf[r_lo:r_hi]
        else:
            x_q = x
            pos_q = pos
            kw_w = kw[:, core.idx_dim :]
            q_rows = rows
            seq_cnt = num_gens
            kv_lens = step["kv_lens_cuda"][:num_gens]
            blk_off = step["indexer_k_cache_block_offsets"][:num_gens]
            sched = step["scheduler_metadata_buffer"]
            out_buf = topk_buf

        if x_q.is_cuda and q_rows > 64 and x_q.is_contiguous() and x_q.shape[1] == 6144:
            q_codes, q_sc = layer_norm_fp8_quant(x_q, ix.q_norm_w, ix.q_norm_b, core.idx_eps)
            q = torch.reshape(
                fp8_prequantized_swap_ab_gemm(
                    q_codes, q_sc, ix.wq_b, ix.wq_b_s, torch.bfloat16, True
                ),
                [q_rows, core.idx_heads, -1],
            )
        else:
            qn = layer_norm(x_q, ix.q_norm_w, ix.q_norm_b, core.idx_eps)
            q = torch.reshape(
                self._linear_fp8(qn, ix.wq_b, ix.wq_b_s), [q_rows, core.idx_heads, -1]
            )
        q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
        weights = torch.empty([q_rows, core.idx_heads], dtype=torch.float32, device=x.device)
        q_fp8, weights = ssmax_indexer_q_side_fused(
            q, pos_q, ix.ssmax_s, ix.ssmax_b, table, kw_w, core.idx_weight_scale, q_fp8, weights
        )
        col_width = s.col_width if s is not None else core._max_ctx_len
        logits = cute_dsl_fp8_paged_mqa_logits(
            torch.reshape(q_fp8, [seq_cnt, next_n, core.idx_heads, core.idx_dim]),
            k_pool,
            weights,
            kv_lens,
            blk_off,
            sched,
            col_width,
        )
        if not run_decode_topk_varlen(logits, kv_lens, out_buf, next_n, col_width):
            if next_n != 1 or core._ix_topk is None:
                indexer_topk_decode(
                    logits, kv_lens, out_buf, next_n, core.idx_topk, 1,
                    step["radix_aux_indices"], step["radix_aux_logits"],
                )  # fmt: skip
            else:
                cute_dsl_radix_topk_decode(
                    logits, kv_lens, out_buf, next_n=1, compiled=core._ix_topk
                )
        if use_r3 and not use_r5_dec:
            symm = self._symm_attn_comm
            assert symm is not None
            symm_attn_allgather_u32(out_buf, topk_buf, symm)

    def _dense_mlp(self, o, L):
        low_m_max = 128 if L.mlp_dn.shape[1] >= 4096 else 64
        if o.is_cuda and o.shape[0] <= low_m_max and o.is_contiguous():
            return fused_fp8_shared_expert_low_m_op(o, L.mlp_gu, L.mlp_gu_s, L.mlp_dn, L.mlp_dn_s)
        gu = self._linear_fp8(o, L.mlp_gu, L.mlp_gu_s)
        if o.is_cuda and L.mlp_dn.shape[1] % 512 == 0 and gu.is_contiguous():
            aq, as_ = silu_and_mul_fp8_quant(gu)
            return fp8_prequantized_swap_ab_gemm(
                aq, as_, L.mlp_dn, L.mlp_dn_s, torch.bfloat16, True
            )
        act = flashinfer_silu_and_mul(gu)
        return self._linear_fp8(act, L.mlp_dn, L.mlp_dn_s)

    def _mlp(self, o, L, *, xq: torch.Tensor | None = None, xs: torch.Tensor | None = None):
        core = self.core
        shared = self._dense_mlp(o, L)
        m = L.moe
        if m is None:
            return shared
        logits = cublas_mm(o, m.router, None, torch.float32)
        ids, weights = renorm_moe_routing_op(logits, core.topk, torch.bfloat16)
        if xq is None or xs is None:
            xq, xs = fp4_quantize(o, m.gscale, _NVFP4_SF_VEC, False, _NVFP4_SF_LINEAR)
        routed = fp4_block_scale_moe_runner(
            None, None, xq, xs.reshape(-1).view(torch.float8_e4m3fn), m.fc1_w, m.fc1_s, None, None,
            None, None, m.fc2_w, m.fc2_s, None, m.out1, m.out1_gate, m.out2, core.num_experts,
            core.topk, None, None, core.moe_inter, core.expert_offset, core.local_experts, None,
            _MOE_ROUTING_METHOD, True, _MOE_ACT_SWIGLU, topk_weights=weights, topk_ids=ids,
            tune_max_num_tokens=core.max_num_tokens,
        )[0]  # fmt: skip
        return routed, shared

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
        skip_gen = step["skip_gen"]
        pos = torch.reshape(position_ids, [-1])
        req_idx = step["req_idx_per_token"][:rows]
        if skip_gen:
            topk_buf = step["topk_indices_buffer"][:rows]
        else:
            topk_buf = torch.empty([rows, core.idx_topk], dtype=torch.int32, device=dev)
        num_gens = step["num_seqs"]
        col_width = effective_gen_col_width(step, 0, num_gens, core._max_ctx_len)
        symm = self._symm_attn_comm
        use_r5_dec = (
            not skip_gen
            and core.tp_size == 4
            and (rows % 4) == 0
            and should_use_tp4_a2a_64h(rows, is_prefill=False, symm_comm=symm)
        )
        use_r3 = (
            not skip_gen
            and core.tp_size == 4
            and should_use_tp4_seq_split_decode(num_gens, rows, col_width, symm_comm=symm)
        )
        r3_sched = None
        if use_r3 and self._r3_sched is not None:
            b_r = num_gens // core.tp_size
            b_lo = core.tp_rank * b_r
            self._r3_sched.copy_(
                get_paged_mqa_logits_metadata(
                    step["kv_lens_cuda"][b_lo : b_lo + b_r].view(-1, 1), 64, self._num_sms
                ),
                non_blocking=True,
            )
            r3_sched = self._r3_sched
        scratch = self._scratch(
            rows,
            h.dtype,
            dev,
            use_r3=use_r3,
            use_r5_dec=use_r5_dec,
            r3_sched=r3_sched,
            col_width=col_width,
        )

        x = flashinfer_rmsnorm(h, self._norm0, core.eps)
        residual = h
        spec_metadata = kwargs.get("spec_metadata")
        use_persistent_tp4 = self._moe_dispatcher is not None and 2 <= rows <= 24
        use_nvfp4_ar = (
            core._lamport is not None and rows <= ONE_SHOT_ROWS and not use_persistent_tp4
        )
        for layer_idx, L in enumerate(self._layers):
            attn_out = self._attention(step, L, x, pos, req_idx, topk_buf, scratch, skip_gen)
            partial = self._linear_fp8(attn_out, L.wo, L.wo_s)
            if L.moe is None:
                o = cute_dsl_allreduce_add_rmsnorm(
                    partial, residual, L.ffn_norm, torch.empty_like(partial), core._lamport
                )
                mlp = self._dense_mlp(o, L)
                x = cute_dsl_allreduce_add_rmsnorm(
                    mlp, residual, L.next_norm, torch.empty_like(mlp), core._lamport
                )
            elif self._moe_dispatcher is not None:
                if use_nvfp4_ar:
                    o, xq, xs = allreduce_add_rmsnorm_nvfp4(
                        partial, residual, L.ffn_norm, L.moe.gscale, core._lamport
                    )
                    x = self._moe_dispatcher.run_moe_and_ar(o, residual, L, xq=xq, xs=xs)
                else:
                    o = cute_dsl_allreduce_add_rmsnorm(
                        partial, residual, L.ffn_norm, torch.empty_like(partial), core._lamport
                    )
                    x = self._moe_dispatcher.run_moe_and_ar(o, residual, L)
            else:
                if use_nvfp4_ar:
                    o, xq, xs = allreduce_add_rmsnorm_nvfp4(
                        partial, residual, L.ffn_norm, L.moe.gscale, core._lamport
                    )
                else:
                    o = cute_dsl_allreduce_add_rmsnorm(
                        partial, residual, L.ffn_norm, torch.empty_like(partial), core._lamport
                    )
                    xq = xs = None
                routed, shared = self._mlp(o, L, xq=xq, xs=xs)
                x = allreduce_add2_rmsnorm(
                    routed, shared, residual, L.next_norm, torch.empty_like(shared), core._lamport
                )
            if spec_metadata is not None:
                spec_metadata.maybe_capture_hidden_states(layer_idx, residual)
        return x

    def _scratch(
        self,
        rows: int,
        dtype,
        dev,
        *,
        use_r3: bool = False,
        use_r5_dec: bool = False,
        r3_sched=None,
        col_width: int = 0,
    ) -> SimpleNamespace:
        core = self.core
        bf16 = dict(dtype=dtype, device=dev)
        return SimpleNamespace(
            attn_out=torch.empty([rows, core.heads * core.v_dim], **bf16),
            fused_q=torch.empty([rows, core.heads, core.lat_dim], **bf16),
            nope_lat=torch.zeros([rows, core.lat_dim], **bf16),
            lat_out=torch.empty([rows, core.heads, core.kv_lora], **bf16),
            lat64_dec=(
                torch.empty([rows // core.tp_size, _FLASH_MLA_HEADS, core.kv_lora], **bf16)
                if use_r5_dec
                else None
            ),
            sched=get_mla_metadata()[0] if use_r5_dec else None,
            use_r3=use_r3,
            use_r5_dec=use_r5_dec,
            r3_sched=r3_sched,
            col_width=col_width or core._max_ctx_len,
        )

    def _attention(self, step, L, x, pos, req_idx, topk_buf, s, skip_gen: bool):
        core = self.core
        rows = x.shape[0]
        side = self._attn_side_stream
        use_overlap = TWO_STREAM_OVERLAP and L.indexer is not None and side is not None
        main = torch.cuda.current_stream() if use_overlap else None
        if use_overlap:
            assert main is not None and side is not None
            side.wait_stream(main)
            with torch.cuda.stream(side):
                self._indexer(step, x, pos, L, topk_buf, skip_gen, s)
        q = self._linear_fp8(x, L.wq, L.wq_s)
        q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
        fq = s.fused_q[:, : core.heads]
        ssmax_scaling_fused_q(q3, pos, L.ssmax_s, L.ssmax_b, q3, fq[..., core.kv_lora :], L.rope)
        if L.indexer is not None and not use_overlap:
            self._indexer(step, x, pos, L, topk_buf, skip_gen, s)
        bmm_out(
            torch.transpose(q3[..., : L.nope], 0, 1), L.k_b,
            torch.transpose(fq[..., : core.kv_lora], 0, 1),
        )  # fmt: skip
        if L.owner:
            if x.is_cuda:
                kv = cublas_mm(x, L.wkv_a)
                fused_kv_norm_rope_append(
                    kv,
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
                ds_mla_rope_append(
                    self._latent(x, L, s.nope_lat), fq, pos, core._rope.indexer, req_idx,
                    step["block_table"], step["latent_pool"], core._pool_row[L.index], L.rope,
                )  # fmt: skip
        if use_overlap:
            assert main is not None and side is not None
            main.wait_stream(side)
        if s.use_r5_dec:
            symm = self._symm_attn_comm
            assert symm is not None
            q_r = rows // core.tp_size
            r_lo = core.tp_rank * q_r
            r_hi = r_lo + q_r
            slots = convert_req_index_to_global(
                req_idx[r_lo:r_hi], step["block_table"], topk_buf[r_lo:r_hi],
                step["tokens_per_block"], core.idx_topk, core._stride_factor,
                core._pool_row[L.kv_source],
            )  # fmt: skip
            q64 = symm_attn_a2a_q_to_64h(fq, symm)
            flash_mla_sparse_decode(
                q64, step["latent_kv"], slots, s.sched, core.softmax_scale, s.lat64_dec
            )
            lat = symm_attn_a2a_o_from_64h(s.lat64_dec, symm, s.lat_out)
            bmm_out(
                torch.transpose(lat, 0, 1),
                L.v_b_t,
                torch.transpose(torch.reshape(s.attn_out, [rows, core.heads, core.v_dim]), 0, 1),
            )
            return s.attn_out
        if supports_fused_vup(rows, core._mla_decode) and L.v_b is not None:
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
        slots = convert_req_index_to_global(
            req_idx, step["block_table"], topk_buf, step["tokens_per_block"], core.idx_topk,
            core._stride_factor, core._pool_row[L.kv_source],
        )  # fmt: skip
        cute_dsl_ds_mla_sparse_decode(
            s.fused_q, step["latent_kv"], slots, core.softmax_scale, s.lat_out,
            compiled=core._mla_decode,
        )  # fmt: skip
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
        if noise_embedding.is_cuda and ctx_page_table is not None:
            return _sm103_dspark_block(
                self.core,
                draft,
                noise_embedding,
                query_positions,
                num_ctx_per_req,
                ctx_cache_batch_idx,
                ctx_kv_cache,
                ctx_page_table,
                is_tp=True,
            )
        # Only the worker's fused paged-latent preparation places the block
        # (block_placement), and a drafter with embed_draft_block does not take
        # it; this decode reads its context window through ctx_page_table.
        del block_placement
        draft._build_fused_kv_buffers()
        draft._ensure_rope()
        core = self.core
        batch, block, hidden = noise_embedding.shape
        rows = batch * block
        # Gather a bounded window, not every page in the configured context.
        # Invalid padding slots are masked even if their pages are allocated.
        lengths = num_ctx_per_req[:batch].long()
        offsets = torch.arange(draft.window, device=noise_embedding.device)
        positions = (lengths - draft.window).clamp_min(0)[:, None] + offsets[None, :]
        valid = positions < lengths[:, None]
        slots = ctx_cache_batch_idx.long()
        if ctx_page_table is not None:
            page_size = ctx_kv_cache[0].shape[-2]
            table = ctx_page_table.index_select(0, slots).long()
            safe_positions = positions.clamp(max=table.shape[1] * page_size - 1)
            pages = table.gather(1, safe_positions // page_size).clamp_min(0)
            page_offsets = safe_positions % page_size
        else:
            safe_positions = positions.clamp(max=ctx_k_cache.shape[2] - 1)
        key_valid = torch.cat(
            (valid, torch.ones(batch, block, dtype=torch.bool, device=valid.device)), dim=1
        )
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
        residual = noise_embedding.reshape(rows, hidden).clone()
        normalized = torch.empty_like(residual)
        x = flashinfer_rmsnorm(residual, draft._layers[0].attn_norm, core.eps)
        for i, layer in enumerate(draft._layers):
            q = cublas_mm(x, layer.q, None, None).view(batch, block, core.heads, core.qk_dim)
            bmm_out(
                q[..., : core.nope].reshape(rows, core.heads, core.nope).transpose(0, 1),
                layer.k_b,
                query[..., : core.kv_lora].view(rows, core.heads, core.kv_lora).transpose(0, 1),
            )
            query[..., core.kv_lora :].copy_(draft._rotate(q[..., core.nope :], query_positions))
            kv = cublas_mm(x, layer.kv_a, None, None)
            content = flashinfer_rmsnorm(
                kv[:, : core.kv_lora].contiguous(), layer.kv_norm, core.eps
            )
            block_kv = torch.cat(
                (
                    content.view(batch, block, core.kv_lora),
                    draft._rotate(
                        kv[:, core.kv_lora :].view(batch, block, core.rope_dim), query_positions
                    ),
                ),
                dim=-1,
            )
            if ctx_page_table is not None:
                context = ctx_kv_cache[i][:, 0, 0][pages, page_offsets]
            else:
                context = ctx_k_cache[slots[:, None], i, safe_positions, 0]
            # Zero masked values as well as scores: 0 * an uninitialized
            # NaN in the latent pool must not contaminate the weighted sum.
            context = context.masked_fill(~valid.unsqueeze(-1), 0)
            keys = torch.cat((context, block_kv), dim=1)
            scores = torch.einsum("bshd,btd->bsht", query, keys).float() * core.softmax_scale
            scores = scores.masked_fill(~key_valid[:, None, None, :], float("-inf"))
            probabilities = torch.softmax(scores, dim=-1).to(keys.dtype)
            latent = torch.einsum("bsht,btc->bshc", probabilities, keys[..., : core.kv_lora])
            bmm_out(
                latent.reshape(rows, core.heads, core.kv_lora).transpose(0, 1),
                layer.v_b.transpose(1, 2),
                values.transpose(0, 1),
            )
            partial = cublas_mm(values.reshape(rows, -1), layer.out, None, None)
            o = cute_dsl_allreduce_add_rmsnorm(
                partial, residual, layer.ffn_norm, normalized, core._lamport
            )
            gate = cublas_mm(o, layer.gate, None, None)
            up = cublas_mm(o, layer.up, None, None)
            activated = flashinfer_silu_and_mul(torch.cat((gate, up), dim=-1))
            mlp = cublas_mm(activated, layer.down, None, None)
            x = cute_dsl_allreduce_add_rmsnorm(
                mlp, residual, layer.next_norm, normalized, core._lamport
            )
        return x


class ModelingV2MistralLarge4Nvfp4Sm103Tp(
    DecoderModelForCausalLM[MistralLarge4TpModelingV2, PretrainedConfig]
):
    # The engine builds this owner-only fp8_ds_mla latent pool in place of the DSA V2 manager
    # it resolves for the checkpoint's sparse attention config.
    runtime_hooks = build_tp_runtime_hooks(sm103_opts=True)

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
        self.runtime_hooks = build_tp_runtime_hooks(model_config.mapping, sm103_opts=True)
        self.softcap = float(cfg.softmax_tanh_gating)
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

    def _gather_capped_local_logits(self, local: torch.Tensor) -> torch.Tensor:
        logits = tp_allgather(local, self.model_config.mapping, dim=-1).float()
        return tanh_softcap(logits, self.softcap)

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
        if self.spec_worker is not None and callable(
            getattr(self.spec_worker, "post_load_weights", None)
        ):
            self.spec_worker.post_load_weights()
