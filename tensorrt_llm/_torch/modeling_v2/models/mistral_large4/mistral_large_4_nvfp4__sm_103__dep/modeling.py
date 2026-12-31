# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: mistral-large-4-nvfp4 / sm_103 / dep, native text and image inference.

72 layers, hidden 6144, 64 query heads. Attention is MLA without a q-LoRA (`wq` straight to
64 x 128), a 512-wide latent plus a 64-wide rope key, and DeepSeek Sparse Attention: an
indexer on the 44 `index_sharing == 'full'` layers selects 2048 positions per query row and
each 'shared' layer reuses the selection of the most recent full layer. Every fourth layer
(`i % 4 == 3`) takes no rope, for MLA and for its indexer; the NoPE layers 39, 43, ..., 71 own
no latent and attend over layer 35's. Queries are scaled by SSMax, `s * log(pos + 1) + b` per
head, on MLA and on the indexer. Layer 0 is a dense SwiGLU MLP, layers 1-71 MoE (128 experts,
softmax top-4 renormalised, one shared expert). The final logits are soft-capped at
`softmax_tanh_gating`.

The checkpoint is ModelOpt `MIXED_PRECISION`. The routed experts are NVFP4 W4A4: e2m1 weights
with one e4m3 scale per 16 inputs and a global scale per expert, and activations quantized to
NVFP4 under one static global scale per layer and projection. `wq`, `wo`, the indexer's `wq_b`
and the dense and shared MLPs are FP8 e4m3 with 128x128 power-of-two block scales and dynamic
1x128 activation scales. The rest is bf16. The latent KV pool is fp8_ds_mla (656 B per token
and owner layer: 512 e4m3 codes with one power-of-two fp32 scale per 128, and the 64-wide rope
key in bf16), owned by `MistralLarge4CacheManager` and per rank under attention DP; the indexer
key pool is fp8 with one scale per key.

`dep` is attention data parallel over the ranks of the mapping, four on one node or eight on
two nodes of four (dep8): each rank serves its own requests with the whole model outside the
routed experts -- all 64 heads, the latent, the indexer, the dense layer-0 MLP, the shared
expert and the full-vocabulary `lm_head` -- and holds the KV of its own requests only. Nothing
before the routed experts communicates. The routed experts are expert parallel,
`n_routed_experts / moe_ep_size` of the 128 per rank (32 at dep4, 16 at dep8): each MoE layer
zero-pads the rank's rows to the largest rank's count, gathers every rank's rows before the
router (so every rank routes the identical token set and the windows tile the expert ids
exactly once), runs the router, the routing, the NVFP4 quantization and this rank's window over
the gathered rows in calls of at most `expert_call_tokens` rows, and reduce-scatters the partial
sums back to each rank's own rows. Every rank issues the same collective sequence whatever its
batch -- one gather and one reduce-scatter per MoE layer, of the same size -- in the prefill and
the decode target alike.

The absorbed form throughout: `fused_q = [q_nope @ W_UK | rope(q_pe)]` (576 wide) against the
pooled `[c_kv | k_pe]` latent rows, then `@ W_UV`. Context rows attend over the selection (the
engine's causal index on a step it skipped the indexer) with FlashMLA's bf16 sparse prefill
over the requests' latent rows dequantized out of the pool, so they read the FP8-rounded latent
as the reference does; generation rows run FlashMLA's sparse fp8 decode over the pool itself.
Both kernels take the rank's 64 heads in one call.

No path is selected by the serving configuration: each step chooses from its own sizes, and
every buffer is sized from the engine's quantities (the attention metadata's max_num_tokens,
max_num_requests, max_seq_len and runtime_features). The context rows take one of two paths,
chosen per step by the rank's own context KV (every context request's cached and new rows):
while it fits the held workspace, the sparse prefill over those rows dequantized into it; past
it, each context row as a one-row sequence of the sparse fp8 decode over the pool itself, as
generation rows always run. The held workspace, allocated on the first context step, has room
for the most context KV one step can attend, twice over, up to 2**19 rows
(`_ctx_workspace_rows`): a step whose context KV fits twice keeps layer 35's rows beside its
own for the NoPE layers attending over that latent, a longer one gathers them again for each
of those layers. An indexer chunk the engine packs past `max_seq_len` keys is scored request
by request, the indexer's logits are tiled under a budget from the engine's max_num_tokens and
max_seq_len (`_prefill_logits_budget`), each tile scored with a split-KV schedule built once per
step (every SM busy whatever the tile's row count) and selected with the self-sampling GVR
top-k (`_select_ctx`), and the expert path's calls take the world's `_EXPERT_CALL_TOKENS`, or
`_EXPERT_CALL_TOKENS_CHUNKED` under chunked prefill."""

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
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import step_contract_enabled
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (
    flashinfer_silu_and_mul,
)
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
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
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark.sm103_draft import (
    Sm103DepDraftModel as DraftModel,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark.sm103_draft import (
    _sm103_dspark_block,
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
    Dep4MoeDispatcher,
    build_dep4_moe_dispatcher,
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
    build_dep_runtime_hooks,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor.guided_decoder import CapturableGuidedDecoder
from tensorrt_llm._utils import mpi_disabled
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
    _moe_scalars,
    _padded_rows,
    _padding_rows,
    _prefill_blocks,
    _rope_tables,
)
from ..common import _prefill_logits_budget as _shared_prefill_logits_budget
from ..common import _step_common as _shared_step_common
from ..deployment import check_deployment as _check_deployment
from ..vision import VisionTower, _image_rows, _splice_image_rows
from . import weights as _weights


def _prefill_logits_budget(max_num_tokens: int, max_seq_len: int) -> int:
    return _shared_prefill_logits_budget(max_num_tokens, max_seq_len, _PREFILL_LOGITS_CEILING)


def _step_common(md: TrtllmAttentionMetadata, indexer_layers: list[int]) -> dict:
    return _shared_step_common(md, indexer_layers, include_all_rank_num_tokens=True)


# fp8_mqa_logits allocates a `[q_rows, kv_rows]` fp32 score matrix per call; the context
# queries are tiled to keep it under the engine's budget (`_prefill_logits_budget`). Context
# steps are not captured.
# capacity: fixed: the budget's ceiling (256 MiB): 64 rows at 1048576 keys. The engine's first
# context step leaves one tile's block cached, device memory held once up beside the KV pool: a
# 1 GiB tile (1 << 28) left a dep4 rank under the 2%-of-device free-memory margin at 0.9 of free
# memory to KV at max_seq_len 1048576.
_PREFILL_LOGITS_CEILING = 1 << 26
# capacity: fixed: by attention-DP world size, the most gathered tokens one router / routing /
# NVFP4-quantize / expert call takes, the token column those entries are certified to at that
# world's expert window. At 4 ranks (32 local experts) the gathered set is up to
# 4 x max_num_tokens = 131072 rows, one call per MoE layer. At 8 ranks (16 local experts) it is
# up to 8 x max_num_tokens = 262144 rows, in calls of 32768: the call bounds the runner's
# workspace, whose FC2 rows at 32768 tokens and top-4 stay below 2^31 bytes. A larger gathered
# set runs in chunks of this many rows, whose boundaries depend on the gathered row count alone,
# the same on every rank. A world size not listed here is refused.
_EXPERT_CALL_TOKENS = {4: 131072, 8: 32768}
# capacity: fixed: by attention-DP world size, the calls of an engine under chunked prefill,
# whose steps attend a cached prefix up to max_seq_len and hold the large context workspace:
# 32768 at both, a token column the expert path's entries are certified to at that world's
# expert window. A call's workspace grows with its rows: at 4 ranks one call over all 131072
# gathered rows leaves the engine about 5.6 GiB less free memory once up, more than max_seq_len
# 1048576's margin spares; so the 131072 rows run in four calls. The chunks give one call's bits
# (test_modeling_v2_routed_experts.py).
_EXPERT_CALL_TOKENS_CHUNKED = {4: 32768, 8: 32768}


def _layer_views(core: "MistralLarge4DepModelingV2") -> list[SimpleNamespace]:
    """Every layer's operands, as the views the entries read: GEMM operands transposed (`.t()`,
    the column-major `[K, N]` cuBLAS and the FP8 GEMM read), the FP8 scale storage transposed to
    the MN-major operand, `wkv_b` split into the absorption pair over all 64 heads, and the
    NVFP4 MoE's call scalars (`_moe_scalars`). `next_norm` is the next layer's input norm, the
    final norm after the last layer. A sharer's absorption pair is its own `wkv_b`; its latent is
    its source's."""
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
                v_b_t=torch.transpose(kvb[hn:].reshape(heads, v_dim, kv_lora), 1, 2),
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


class MistralLarge4DepModelingV2(DecoderModel):
    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        # The expert path's communicator: the attention-DP ranks, four on one node or eight over
        # both nodes, in the order `all_rank_num_tokens` lists them and the gather concatenates
        # them.
        self.dp_group = list(mapping.tp_group)
        self.dp_rank = mapping.tp_rank

        self.num_layers = cfg.num_hidden_layers
        self.hidden = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        # Attention DP: every rank runs every head on its own requests.
        self.heads = cfg.num_attention_heads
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
        self.moe_inter = cfg.moe_intermediate_size
        self.local_experts = self.num_experts // mapping.moe_ep_size
        self.expert_offset = self.local_experts * mapping.moe_ep_rank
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
        # The engine's sizes, fixed on the first step (`_derive_first_step`): the indexer's
        # prefill logits budget, the held context workspace's rows, the most gathered rows one
        # expert-path call takes and the MoE autotuner's largest bucket.
        self.prefill_logits_budget = 0
        self.ctx_workspace_rows = 0
        self.expert_call_tokens = 0
        self.expert_tune_tokens = 0
        # The decode top-k's handle, built on the first step at a scorer width it serves.
        self._ix_topk = None
        self._side_stream: torch.cuda.Stream | None = None
        self._attn_side_stream: torch.cuda.Stream | None = None
        self._moe_dispatcher: Optional[Dep4MoeDispatcher] = None
        self.dp_pg = None
        self._prefill = self._decode = None

    def initialize_dummy_state(self, low: float, high: float, seed: int) -> None:
        """Fill packed UE8M0 FP8 weight scales (`int32`) skipped by `initialize_dummy_weights`."""
        for param in self.w.values():
            if param.dtype == torch.int32:
                param.data.fill_(0x7F7F7F7F)

    def post_load_weights(self) -> None:
        """Derive what the weights fix, build the kernels, the shared expert's stream and the
        communicator handle, then the targets.

        Named for the shell hook that drives it. Everything compiles here or on the first
        (eager) step: a first compile inside a CUDA-graph capture breaks the graph. The side
        stream is made here too: a stream created inside a capture is not capturable.
        """
        dev = torch.cuda.current_device()
        self.build_kernels(dev)
        self._side_stream = torch.cuda.Stream(device=dev)
        self._attn_side_stream = torch.cuda.Stream(device=dev)
        # The collectives' communicator flavor, as the engine's own collectives pick it: the
        # MPI session's, or the tensor-parallel process group's when MPI is disabled.
        mapping = self.model_config.mapping
        self.dp_pg = mapping.tp_group_pg.boxed() if mpi_disabled() else None
        self._moe_dispatcher = build_dep4_moe_dispatcher(self)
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
            max_toks = int(getattr(self.model_config, "max_num_tokens", 16384) or 16384)
            precompile_winning_fp8_gemv_sm103(
                dev,
                gemv_shapes,
                swiglu_shapes=swiglu_shapes,
                max_num_tokens=max_toks,
                streams=(self._side_stream,),
            )
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)

    def build_kernels(self, dev: int) -> None:
        """The rank-local derivations: the rope tables."""
        self._rope = _rope_tables(
            self.model_config.pretrained_config,
            self.w["lerope_alpha"],
            self.rope_rows,
            self.w["final_norm"].dtype,
            self.w["final_norm"].device,
        )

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
        # The expert path's calls at this world size: the smaller ones under chunked prefill,
        # the engines whose steps attend a cached prefix up to max_seq_len and hold the large
        # context workspace.
        calls = (
            _EXPERT_CALL_TOKENS_CHUNKED
            if md.runtime_features.chunked_prefill
            else _EXPERT_CALL_TOKENS
        )
        self.expert_call_tokens = calls[len(self.dp_group)]
        # capacity: max_num_tokens -- the MoE autotuner's largest bucket, the most rows one
        # expert call holds: every rank's max_num_tokens gathered, capped at one call.
        self.expert_tune_tokens = min(
            self.expert_call_tokens, len(self.dp_group) * md.max_num_tokens
        )
        logger.info(
            f"modeling_v2 Mistral Large 4 NVFP4: sized from the engine: prefill logits budget "
            f"{self.prefill_logits_budget}, context workspace {self.ctx_workspace_rows} rows, "
            f"expert calls of {self.expert_call_tokens} rows"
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
                tp_size=1,
            )
        self._derived_for = md.kv_cache_manager

    def _select_target(self, attn_metadata) -> "PrefillTarget | DecodeTarget":
        """Which target runs this step: one host-side integer read. A mixed batch goes to
        prefill, so prefill is the general case and decode the specialization that may assume
        it has no context rows. The ranks' choices differ in one step and need not agree: both
        targets issue the same collectives."""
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
        logger.debug(
            f"modeling_v2 Mistral Large 4 NVFP4 attention-DP rank {self.dp_rank}: all_rank_num_tokens "
            f"{attn_metadata.all_rank_num_tokens}, num_contexts {attn_metadata.num_contexts}"
        )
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

    def __init__(self, core: MistralLarge4DepModelingV2) -> None:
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
        indexer's prefill windows and key gather mappings, and the context requests' KV
        offsets the context workspace is laid out by and their host prefix sums."""
        step = _step_common(md, self.core.indexer_layers)
        ctx = md.num_contexts
        # The engine splits the indexer's prefill queries across ranks only without attention
        # DP; under it each rank's chunks cover every context row of its own requests, and a
        # split would leave the rows outside this rank's share unselected.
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

    def _indexer(self, step, x, pos, L, topk_buf, tc: int, skip_ctx: bool, skip_gen: bool):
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
                # Its range check is a host sync: once, on the first (eager) call.
                validate=not core._ix_k_checked,
            )  # fmt: skip
            core._ix_k_checked = True
        if skip_ctx and skip_gen:
            return
        if x.is_cuda and rows > 64 and x.is_contiguous() and x.shape[1] == 6144:
            q_codes, q_sc = layer_norm_fp8_quant(x, ix.q_norm_w, ix.q_norm_b, core.idx_eps)
            q = torch.reshape(
                fp8_prequantized_swap_ab_gemm(
                    q_codes, q_sc, ix.wq_b, ix.wq_b_s, torch.bfloat16, True
                ),
                [rows, core.idx_heads, -1],
            )
        else:
            qn = layer_norm(x, ix.q_norm_w, ix.q_norm_b, core.idx_eps)
            q = torch.reshape(self._linear_fp8(qn, ix.wq_b, ix.wq_b_s), [rows, core.idx_heads, -1])
        q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
        weights = torch.empty([rows, core.idx_heads], dtype=torch.float32, device=x.device)
        # SSMax, rope, e4m3 and the head weights (read in place out of `kw`) in one launch.
        q_fp8, weights = ssmax_indexer_q_side_fused(
            q, pos, ix.ssmax_s, ix.ssmax_b, table, kw[:, core.idx_dim :],
            core.idx_weight_scale, q_fp8, weights,
        )  # fmt: skip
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

    def _ix_plan(self, step, tc: int, heads: int) -> list[SimpleNamespace]:
        """The step's indexer scoring plan with SM-wave-aligned prefill tiles."""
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
        """Select `index_topk` positions for each of the `tc` context rows into `topk_buf`,
        window-local, along the step's scoring plan (`_ix_plan`): per block, gather its keys
        out of the layer's key pool through the step's full-KV mappings, then per query tile
        score its rows against them with the tile's split-KV schedule, which spreads each
        query block's keys over the SMs (a 64-row tile at 1048576 keys keeps every SM busy,
        the grid-stride call 16), and select over each row's window with the self-sampling
        GVR top-k, one streaming pass per row. Both answer as the grid-stride scorer and the
        radix top-k: the logits bitwise, the selection the same set up to the keys tied at a
        row's 2048th score. A block with no key leaves its rows' slots empty (-1), and each
        tile's logits are freed before the next tile's are allocated."""
        core = self.core
        plan = step.get("ix_plan")
        if plan is None:
            plan = step["ix_plan"] = self._ix_plan(step, tc, q_fp8.shape[1])
        if self._gvr_ws is None:
            # On the first context step, which the KV-capacity estimate's profiling forward
            # is: the pool is sized with the top-k's scratch held, and every top-k launch this
            # engine's tiles reach compiles here rather than on a served step (each tile holds
            # at most the logits budget, one block at most max_seq_len keys).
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
                # No key to select from: every slot of the block's rows is empty.
                topk_buf[block.token_start : block.token_end].fill_(-1)
                continue
            ck, cs = indexer_k_cache_gather_op(
                k_pool, step["slot_mapping_fp8_fullkv"], step["slot_mapping_scale_fullkv"],
                block.k_token_start, block.n_k, core.idx_dim,
            )  # fmt: skip
            cs = torch.reshape(cs, [-1])
            for lo, hi, ks, ke, schedule in block.tiles:
                logits = fp8_mqa_logits(
                    q_fp8[lo:hi], (ck, cs), weights[lo:hi], ks, ke, schedule_meta=schedule
                )
                cute_dsl_gvr_topk_prefill(
                    logits, ks, ke, topk_buf[lo:hi], core.idx_topk, self._gvr_ws
                )
                # Freed before the next tile's is allocated: one tile is live at a time.
                del logits

    def _attn_ctx(
        self, step, L, fused_q, lat_out, req_idx, topk_buf, ctx, *, allow_view: bool = False
    ):
        """Sparse MLA over the context rows into `lat_out`, selecting paged-direct or BF16 workspace."""
        core = self.core
        tc = fused_q.shape[0]
        src = L.kv_source
        has_kept = src in ctx.ws
        is_shared_src = core.shared_source[src] and ctx.kept is not None
        use_paged_direct = (ctx.ws_buf is None) or should_bypass_ctx_workspace(
            tc,
            ctx.n_kv,
            is_tp4=False,
            is_shared_source=is_shared_src,
            has_kept_ws=has_kept,
            ws_max_rows=ctx.held,
        )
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

    def _attn_gen(self, step, L, fused_q, lat_out, slots, sched):
        """Sparse MLA over the generation rows behind the context rows into `lat_out`."""
        flash_mla_sparse_decode(
            fused_q, step["latent_kv"], slots, sched, self.core.softmax_scale, lat_out
        )

    def _dense(self, o, L):
        """The SwiGLU MLP on this rank's own rows, whole: layer 0's, or a MoE layer's shared
        expert."""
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

    def _moe(self, o, L, padded: int, pad_rows: torch.Tensor | None = None):
        """A MoE layer's MLP on this rank's own rows: the shared expert on its own rows, on the
        side stream, beside the routed experts over every rank's gathered rows.

        The rows are zero-padded to `padded` (the largest rank's count) and gathered before the
        router, so every rank routes the identical `world_size * padded` rows. Router, routing,
        NVFP4 quantization and this rank's expert window (32 experts at 4 ranks, 16 at 8) run
        over them in chunks of at most `expert_call_tokens`, each writing its rows of one
        output, which the reduce-scatter sums over the windows and splits back to `padded` rows
        per rank. The padding rows (`pad_rows`, `_padding_rows`) take expert id -1 after the
        routing, so no rank's window holds them and no expert computes them; their output rows
        come back +0.0 and are dropped. Without `pad_rows` they route to experts 0..3 (an exact
        tie at +0.0) and contribute zero."""
        core = self.core
        m = L.moe
        rows = o.shape[0]
        side = core._side_stream
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            shared = self._dense(o, L)
        o_pad = o if rows == padded else nn.functional.pad(o, [0, 0, 0, padded - rows])
        o_all = allgather(o_pad, None, core.dp_group, core.dp_pg)
        total = o_all.shape[0]
        call = core.expert_call_tokens
        routed_all = None if total <= call else torch.empty_like(o_all)
        for lo in range(0, total, call):
            hi = min(lo + call, total)
            x = o_all[lo:hi]
            logits = cublas_mm(x, m.router, None, torch.float32)
            ids, weights = renorm_moe_routing_op(logits, core.topk, torch.bfloat16)
            if pad_rows is not None:
                # Every routing kernel of the pre-routed runner drops a slot whose id lies
                # outside the rank's window (the small-batch kernels test `expertIdx > -1`, the
                # others a signed `id - first_expert >= 0`), so -1 is local to no rank: the
                # padding rows reach no expert's GEMMs, and the finalize writes a row with no
                # local slot as +0.0. The router, the routing and the quantization still run
                # over every row, so the call's shapes, tile and tactic are the same.
                ids.masked_fill_(pad_rows[lo:hi, None], -1)
            # One NVFP4 quantization under the layer's static scale serves every expert on
            # every rank: the windows' partials sum.
            xq, xs = fp4_quantize(x, m.gscale, _NVFP4_SF_VEC, False, _NVFP4_SF_LINEAR)
            part = fp4_block_scale_moe_runner(
                None, None, xq, xs.view(torch.float8_e4m3fn), m.fc1_w, m.fc1_s, None, None,
                None, None, m.fc2_w, m.fc2_s, None, m.out1, m.out1_gate, m.out2,
                core.num_experts, core.topk, None, None, core.moe_inter, core.expert_offset,
                core.local_experts, None, _MOE_ROUTING_METHOD, True, _MOE_ACT_SWIGLU,
                topk_weights=weights, topk_ids=ids, tune_max_num_tokens=core.expert_tune_tokens,
            )[0]  # fmt: skip
            if routed_all is None:
                routed_all = part
            else:
                routed_all[lo:hi].copy_(part)
        routed = reducescatter(routed_all, None, core.dp_group, core.dp_pg)[:rows]
        main.wait_stream(side)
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
        padded = _padded_rows(core, step, rows)
        # The gathered rows that are another rank's padding (or this one's), once per step.
        pad_rows = _padding_rows(step["all_rank_num_tokens"], padded, dev)
        tc = step["num_ctx_tokens"]
        gen = rows - tc
        skip_ctx = step["skip_ctx"]
        skip_gen = step["skip_gen"] if gen else True
        pos = torch.reshape(position_ids, [-1])
        req_idx = step["req_idx_per_token"][:rows]
        topk_buf = self._topk_buf(step, rows, tc, skip_ctx, skip_gen)
        scratch = self._scratch(rows, h.dtype, dev)
        ctx = self._ctx_workspace(step, tc, dev) if tc else None

        x = flashinfer_rmsnorm(h, self._norm0, core.eps)
        residual = h
        spec_metadata = kwargs.get("spec_metadata")
        for layer_idx, L in enumerate(self._layers):
            attn_out = self._attention(
                step, L, x, pos, req_idx, topk_buf, scratch, ctx, tc, skip_ctx, skip_gen
            )
            residual = torch.add(residual, self._linear_fp8(attn_out, L.wo, L.wo_s))
            o = flashinfer_rmsnorm(residual, L.ffn_norm, core.eps)
            if (
                L.moe is not None
                and self._moe_dispatcher is not None
                and sum(step["all_rank_num_tokens"]) <= self._moe_dispatcher.max_total_rows
            ):
                x = self._moe_dispatcher.run_moe_res_norm(
                    o,
                    residual,
                    L,
                    counts=step["all_rank_num_tokens"],
                    layer_idx=layer_idx,
                )
            else:
                mlp = self._dense(o, L) if L.moe is None else self._moe(o, L, padded, pad_rows)
                residual = torch.add(residual, mlp)
                x = flashinfer_rmsnorm(residual, L.next_norm, core.eps)
            if spec_metadata is not None:
                spec_metadata.maybe_capture_hidden_states(layer_idx, residual)
        return x

    def _scratch(self, rows: int, dtype, dev) -> SimpleNamespace:
        """Per-step scratch every layer rewrites in turn: the attention output, the absorbed
        query at the kernels' 64 heads (this rank's first, the rest zero for the step), the
        latent attention output, a NoPE owner's 576-wide latent rows (the rope key zero for
        the step), and the generation rows' FlashMLA scheduler, filled by the step's first
        decode call and shared by the rest."""
        core = self.core
        bf16 = dict(dtype=dtype, device=dev)
        return SimpleNamespace(
            attn_out=torch.empty([rows, core.heads * core.v_dim], **bf16),
            fused_q=torch.zeros([rows, _FLASH_MLA_HEADS, core.lat_dim], **bf16),
            lat_out=torch.empty([rows, core.heads, core.kv_lora], **bf16),
            nope_lat=torch.zeros([rows, core.lat_dim], **bf16),
            sched=get_mla_metadata()[0],
        )

    def _ctx_workspace(self, step, tc: int, dev) -> SimpleNamespace:
        """The context rows' path for the step, chosen once on this rank's host ints from its
        context KV: every context request's cached prefix and new tokens (the engine's
        `num_ctx_kv_tokens` counts the new ones only). Under attention DP the step holds this
        rank's own requests only and the attention has no collective, so each rank takes its
        own path; ranks on different paths meet again only at the expert path's collectives.

        The held workspace, bf16 `[core.ctx_workspace_rows, 576]` (`_ctx_workspace_rows`), is
        allocated on the first context step, whichever path that step takes, and held. The
        engine's KV-capacity estimate runs context steps as its profiling forward and sizes the
        pool after their peak memory (`KvCacheCreator.configure_kv_cache_capacity`), so the pool
        is sized with the workspace held. A generation-only engine runs no context step and
        holds none.

        The workspace path, a step whose context KV fits the held rows: request and position
        per workspace row as the dequantizing gather and the prefill kernel address them, each
        request's offset, the held workspace's first `n_kv` rows, which every layer's gather
        rewrites, and, when the context KV fits twice, the next `n_kv` rows (`kept`), where a
        shared owner's gather stays for the step (`ws`).

        The decode path, a step past the held rows, with no workspace: the context rows'
        sub-batches of at most `_CTX_DECODE_ROWS`, and one FlashMLA scheduler per sub-batch
        size, filled by its first call and shared by the step's layers."""
        # Under KV reuse a context request attends over its cached prefix and its new tokens.
        n_kv = step["ctx_cached_tokens"] + step["num_ctx_tokens"]
        if self._ws_buf is None:
            # On the first context step: the KV-capacity estimate's profiling forward is one,
            # so the peak it measures, which sizes the pool, holds this buffer.
            self._ws_buf = torch.empty(
                [self.core.ctx_workspace_rows, self.core.lat_dim], dtype=torch.bfloat16, device=dev
            )
            logger.info(
                f"modeling_v2 Mistral Large 4 NVFP4: context workspace held, {self._ws_buf.shape[0]} "
                f"rows x {self.core.lat_dim} bf16 ({self._ws_buf.nbytes / 2**20:.0f} MiB)"
            )
        held = self._ws_buf.shape[0]
        bounds = [(lo, min(lo + _CTX_DECODE_ROWS, tc)) for lo in range(0, tc, _CTX_DECODE_ROWS)]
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
                sched={rows: get_mla_metadata()[0] for rows in {hi - lo for lo, hi in bounds}},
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
        )

    def _attention(self, step, L, x, pos, req_idx, topk_buf, s, ctx, tc, skip_ctx, skip_gen):
        """One layer's attention block, both phases, into `s.attn_out` (returned): the query
        with SSMax, the indexer's selection, the absorbed query, the owner's rope and
        fp8_ds_mla append, sparse MLA over the context and the generation rows, and the V
        up-projection."""
        core = self.core
        rows = x.shape[0]
        q = self._linear_fp8(x, L.wq, L.wq_s)
        q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
        fq = s.fused_q[:, : core.heads]
        # SSMax in place; its rope half (a NoPE layer's zero) into the absorbed query's tail.
        ssmax_scaling_fused_q(q3, pos, L.ssmax_s, L.ssmax_b, q3, fq[..., core.kv_lora :], L.rope)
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
        if tc == rows:
            lat = self._attn_ctx(
                step, L, s.fused_q[:tc], s.lat_out[:tc], req_idx, topk_buf, ctx, allow_view=True
            )
            bmm_out(
                torch.transpose(lat, 0, 1),
                L.v_b_t,
                torch.transpose(torch.reshape(s.attn_out, [rows, core.heads, core.v_dim]), 0, 1),
            )
            return s.attn_out
        if tc:
            self._attn_ctx(step, L, s.fused_q[:tc], s.lat_out[:tc], req_idx, topk_buf, ctx)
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
                is_tp=False,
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
            residual = residual + partial
            o = flashinfer_rmsnorm(residual, layer.ffn_norm, core.eps)
            gate = cublas_mm(o, layer.gate, None, None)
            up = cublas_mm(o, layer.up, None, None)
            activated = flashinfer_silu_and_mul(torch.cat((gate, up), dim=-1))
            mlp = cublas_mm(activated, layer.down, None, None)
            residual = residual + mlp
            x = flashinfer_rmsnorm(residual, layer.next_norm, core.eps)
        return x


class DecodeTarget:
    """The specialization: routed to only when there are no context rows. One query row per
    sequence (no speculative decoding); CUDA-graph captured. Its MoE layers issue the same
    collectives as the prefill target's, at the same sizes: a peer rank may be prefilling."""

    def __init__(self, core: MistralLarge4DepModelingV2) -> None:
        """Take the per-layer views once, off the real weights. Everything an engine value
        fixes is read off `self.core` at the call."""
        self.core = core
        self._contract_pending = step_contract_enabled()
        self._layers = _layer_views(core)
        self._embed = core.w["embed"]
        self._norm0 = core.w["l0_attn_norm"]
        self._moe_dispatcher = core._moe_dispatcher
        self._attn_side_stream = core._attn_side_stream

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
        """Append this step's keys to the layer's key pool; unless the engine skipped the
        indexer (every sequence within index_topk), score every sequence's paged keys and
        select `index_topk` positions per row into `topk_buf`."""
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
        if x.is_cuda and rows > 64 and x.is_contiguous() and x.shape[1] == 6144:
            q_codes, q_sc = layer_norm_fp8_quant(x, ix.q_norm_w, ix.q_norm_b, core.idx_eps)
            q = torch.reshape(
                fp8_prequantized_swap_ab_gemm(
                    q_codes, q_sc, ix.wq_b, ix.wq_b_s, torch.bfloat16, True
                ),
                [rows, core.idx_heads, -1],
            )
        else:
            qn = layer_norm(x, ix.q_norm_w, ix.q_norm_b, core.idx_eps)
            q = torch.reshape(self._linear_fp8(qn, ix.wq_b, ix.wq_b_s), [rows, core.idx_heads, -1])
        q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
        weights = torch.empty([rows, core.idx_heads], dtype=torch.float32, device=x.device)
        # SSMax, rope, e4m3 and the head weights (read in place out of `kw`) in one launch.
        q_fp8, weights = ssmax_indexer_q_side_fused(
            q, pos, ix.ssmax_s, ix.ssmax_b, table, kw[:, core.idx_dim :],
            core.idx_weight_scale, q_fp8, weights,
        )  # fmt: skip
        num_gens = step["num_seqs"]
        next_n = rows // num_gens
        kv_lens = step["kv_lens_cuda"][:num_gens]
        col_width = s.col_width if s is not None else core._max_ctx_len
        logits = cute_dsl_fp8_paged_mqa_logits(
            torch.reshape(q_fp8, [num_gens, next_n, core.idx_heads, core.idx_dim]),
            k_pool,
            weights,
            kv_lens,
            step["indexer_k_cache_block_offsets"][:num_gens],
            step["scheduler_metadata_buffer"],
            col_width,
        )
        if not run_decode_topk_varlen(logits, kv_lens, topk_buf, next_n, col_width):
            if next_n != 1 or core._ix_topk is None:
                indexer_topk_decode(
                    logits, kv_lens, topk_buf, next_n, core.idx_topk, 1, step["radix_aux_indices"],
                    step["radix_aux_logits"],
                )  # fmt: skip
            else:
                cute_dsl_radix_topk_decode(
                    logits, kv_lens, topk_buf, next_n=1, compiled=core._ix_topk
                )

    def _dense(self, o, L):
        """The SwiGLU MLP on this rank's own rows, whole: layer 0's, or a MoE layer's shared
        expert."""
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

    def _moe(self, o, L, padded: int, pad_rows: torch.Tensor | None = None):
        """A MoE layer's MLP on this rank's own rows: the shared expert on its own rows, on the
        side stream, beside the routed experts over every rank's gathered rows.

        The rows are zero-padded to `padded` (the largest rank's count) and gathered before the
        router, so every rank routes the identical `world_size * padded` rows. Router, routing,
        NVFP4 quantization and this rank's expert window (32 experts at 4 ranks, 16 at 8) run
        over them in chunks of at most `expert_call_tokens`, each writing its rows of one
        output, which the reduce-scatter sums over the windows and splits back to `padded` rows
        per rank. Beside a
        prefilling peer this rank's few rows gather up to `world_size * max_num_tokens`, so the
        chunking is this target's too. The padding rows (`pad_rows`, `_padding_rows`) take
        expert id -1 after the routing, so no rank's window holds them and no expert computes
        them; their output rows come back +0.0 and are dropped. Without `pad_rows` they route
        to experts 0..3 (an exact tie at +0.0) and contribute zero."""
        core = self.core
        m = L.moe
        rows = o.shape[0]
        side = core._side_stream
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            shared = self._dense(o, L)
        o_pad = o if rows == padded else nn.functional.pad(o, [0, 0, 0, padded - rows])
        o_all = allgather(o_pad, None, core.dp_group, core.dp_pg)
        total = o_all.shape[0]
        call = core.expert_call_tokens
        routed_all = None if total <= call else torch.empty_like(o_all)
        for lo in range(0, total, call):
            hi = min(lo + call, total)
            x = o_all[lo:hi]
            logits = cublas_mm(x, m.router, None, torch.float32)
            ids, weights = renorm_moe_routing_op(logits, core.topk, torch.bfloat16)
            if pad_rows is not None:
                # Every routing kernel of the pre-routed runner drops a slot whose id lies
                # outside the rank's window (the small-batch kernels test `expertIdx > -1`, the
                # others a signed `id - first_expert >= 0`), so -1 is local to no rank: the
                # padding rows reach no expert's GEMMs, and the finalize writes a row with no
                # local slot as +0.0. The router, the routing and the quantization still run
                # over every row, so the call's shapes, tile and tactic are the same.
                ids.masked_fill_(pad_rows[lo:hi, None], -1)
            # One NVFP4 quantization under the layer's static scale serves every expert on
            # every rank: the windows' partials sum.
            xq, xs = fp4_quantize(x, m.gscale, _NVFP4_SF_VEC, False, _NVFP4_SF_LINEAR)
            part = fp4_block_scale_moe_runner(
                None, None, xq, xs.view(torch.float8_e4m3fn), m.fc1_w, m.fc1_s, None, None,
                None, None, m.fc2_w, m.fc2_s, None, m.out1, m.out1_gate, m.out2,
                core.num_experts, core.topk, None, None, core.moe_inter, core.expert_offset,
                core.local_experts, None, _MOE_ROUTING_METHOD, True, _MOE_ACT_SWIGLU,
                topk_weights=weights, topk_ids=ids, tune_max_num_tokens=core.expert_tune_tokens,
            )[0]  # fmt: skip
            if routed_all is None:
                routed_all = part
            else:
                routed_all[lo:hi].copy_(part)
        routed = reducescatter(routed_all, None, core.dp_group, core.dp_pg)[:rows]
        main.wait_stream(side)
        return torch.add(routed, shared)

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
        # Every rank's count, frozen into a capture: the engine replays a decode graph only
        # when every rank is generation-only at the same padded batch, the counts it captured.
        padded = _padded_rows(core, step, rows)
        # The gathered rows that are padding, in an eager step beside a prefilling peer. A
        # captured step takes none: the engine replays a decode graph only when every rank
        # decodes at the captured batch, every count equal, so a graph pads nothing.
        pad_rows = (
            None
            if torch.cuda.is_current_stream_capturing()
            else _padding_rows(step["all_rank_num_tokens"], padded, dev)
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
        col_width = effective_gen_col_width(step, 0, step["num_seqs"], core._max_ctx_len)
        scratch = self._scratch(rows, h.dtype, dev, col_width=col_width)

        x = flashinfer_rmsnorm(h, self._norm0, core.eps)
        residual = h.clone() if inputs_embeds is not None else h
        spec_metadata = kwargs.get("spec_metadata")
        for layer_idx, L in enumerate(self._layers):
            attn_out = self._attention(step, L, x, pos, req_idx, topk_buf, scratch, skip_gen)
            wo_out = self._linear_fp8(attn_out, L.wo, L.wo_s)
            if residual.is_cuda and wo_out.is_contiguous() and residual.is_contiguous():
                o, residual = flashinfer_fused_add_rmsnorm(wo_out, residual, L.ffn_norm, core.eps)
            else:
                residual = torch.add(residual, wo_out)
                o = flashinfer_rmsnorm(residual, L.ffn_norm, core.eps)
            if (
                L.moe is not None
                and self._moe_dispatcher is not None
                and sum(step["all_rank_num_tokens"]) <= self._moe_dispatcher.max_total_rows
            ):
                x = self._moe_dispatcher.run_moe_res_norm(
                    o,
                    residual,
                    L,
                    counts=step["all_rank_num_tokens"],
                    layer_idx=layer_idx,
                )
            else:
                mlp = self._dense(o, L) if L.moe is None else self._moe(o, L, padded, pad_rows)
                residual = torch.add(residual, mlp)
                x = flashinfer_rmsnorm(residual, L.next_norm, core.eps)
            if spec_metadata is not None:
                spec_metadata.maybe_capture_hidden_states(layer_idx, residual)
        return x

    def _scratch(self, rows: int, dtype, dev, *, col_width: int = 0) -> SimpleNamespace:
        core = self.core
        bf16 = dict(dtype=dtype, device=dev)
        return SimpleNamespace(
            attn_out=torch.empty([rows, core.heads * core.v_dim], **bf16),
            fused_q=torch.zeros([rows, _FLASH_MLA_HEADS, core.lat_dim], **bf16),
            nope_lat=torch.zeros([rows, core.lat_dim], **bf16),
            sched=get_mla_metadata()[0],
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
        slots = convert_req_index_to_global(
            req_idx, step["block_table"], topk_buf, step["tokens_per_block"], core.idx_topk,
            core._stride_factor, core._pool_row[L.kv_source],
        )  # fmt: skip
        lat = flash_mla_sparse_decode(
            s.fused_q, step["latent_kv"], slots, s.sched, core.softmax_scale, None
        )[:, : core.heads]
        bmm_out(
            torch.transpose(lat, 0, 1),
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
                is_tp=False,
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
            residual = residual + partial
            o = flashinfer_rmsnorm(residual, layer.ffn_norm, core.eps)
            gate = cublas_mm(o, layer.gate, None, None)
            up = cublas_mm(o, layer.up, None, None)
            activated = flashinfer_silu_and_mul(torch.cat((gate, up), dim=-1))
            mlp = cublas_mm(activated, layer.down, None, None)
            residual = residual + mlp
            x = flashinfer_rmsnorm(residual, layer.next_norm, core.eps)
        return x


class ModelingV2MistralLarge4Nvfp4Sm103Dep(
    DecoderModelForCausalLM[MistralLarge4DepModelingV2, PretrainedConfig]
):
    # The engine builds this owner-only fp8_ds_mla latent pool in place of the DSA V2 manager
    # it resolves for the checkpoint's sparse attention config.
    runtime_hooks = build_dep_runtime_hooks(sm103_opts=True)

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
        self.runtime_hooks = build_dep_runtime_hooks(model_config.mapping, sm103_opts=True)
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
        logits = self.logits_processor(
            nn.functional.embedding(spec_metadata.gather_ids, hidden),
            self.lm_head,
            attn_metadata,
            True,
        )
        return self.spec_worker(
            input_ids=worker_input_ids,
            position_ids=position_ids,
            hidden_states=hidden,
            logits=tanh_softcap(logits, self.softcap),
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
        if self.spec_worker is not None and callable(
            getattr(self.spec_worker, "post_load_weights", None)
        ):
            self.spec_worker.post_load_weights()
