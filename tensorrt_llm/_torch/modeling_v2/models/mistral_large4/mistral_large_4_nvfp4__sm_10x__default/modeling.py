# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: mistral-large-4-nvfp4 / sm_10x / default (layout derived from Mapping).

Text-only, speculation-off language model for Mistral-Large-4-1T-A52B-NVFP4. One ModelCore
serving every 4-rank parallel layout `models/mistral_large4/routing.py` admits on sm_103, with
every sharding and communication path derived from `model_config.mapping`:

**Architecture.** 72 layers, hidden 6144, 64 query heads, MLA without q-LoRA (`wq` straight to
64 x 128), 512-wide latent plus 64-wide rope key, and DeepSeek Sparse Attention: an indexer on
the 44 `index_sharing == 'full'` layers selects 2048 positions per query row and each 'shared'
layer reuses the most recent full layer's selection. Every fourth layer (`i % 4 == 3`) takes no
rope in MLA or its indexer; NoPE layers 39, 43, ..., 71 own no latent and attend over layer
35's. Queries are scaled by per-head SSMax `s * log(pos + 1) + b` on MLA and the indexer, with
LeRoPE-scaled interleaved YaRN tables. Layer 0 is a dense SwiGLU MLP (24576), layers 1-71 MoE
(128 routed experts, softmax top-4 renormalised, width 6144, plus 1 shared expert). Final logits
are soft-capped at `softmax_tanh_gating` (30.0).

**Quantization & KV pools.** ModelOpt `MIXED_PRECISION`: routed experts are NVFP4 W4A4 (group
16, static per-layer activation scale, per-expert global weight scales); `wq`, `wo`, the
indexer's `wq_b`, layer 0's dense MLP and the shared experts are FP8 e4m3 with 128x128
power-of-two block scales and dynamic 1x128 UE8M0 activations; the rest is bf16. The latent KV
pool is `fp8_ds_mla` (656 B per token and owner layer, `MistralLarge4CacheManager`); the indexer
key pool is fp8 with one scale per key.

**Deployments (derived from `model_config.mapping`).** Written for SM 10.x (same family kernels);
routing admits `sm_103` 4-rank deployments only (`sm_107` is not validated and raises `NoTarget`):
* **Attention TP (`enable_attention_dp=False`)** — `tp4` (`moe_tp=4, moe_ep=1`), `tep4`
  (`moe_tp=1, moe_ep=4`), and fallback `tp4` + MoE TP2 x EP2 (`moe_tp=2, moe_ep=2`): 16 query
  heads, dense width 6144 and shared width 1536 per rank; `lm_head` vocab-parallel (51200 rows
  per rank). Generation sparse MLA runs `cute_dsl_ds_mla_sparse_decode` at 16 heads unpadded
  (or `flash_mla_sparse_decode` over 64-head scratch under `_GEN_ATTN_FLASH_MLA`). Each layer
  closes twice (post-`wo` and post-MLP) on fused 4-rank Lamport `cute_dsl_allreduce_add_rmsnorm`.
  Every rank computes its disjoint `(expert_offset..+local_experts) x (moe_tp_rank*moe_inter..+moe_inter)`
  slice of the identical replicated post-attention activations via `fp4_block_scale_moe_runner`,
  adds its shared-expert partial, and sums across all 4 ranks in the single closing all-reduce.
* **Attention DP (`enable_attention_dp=True`)** — `dep4` and fallback `dep4` with
  `enable_lm_head_tp_in_adp=True`: all 64 query heads, full dense MLP (24576) and full shared
  expert (6144) replicated per rank; generation sparse MLA runs `flash_mla_sparse_decode` at 64
  heads directly. No collective after `wo` (local `torch.add` + `flashinfer_rmsnorm`). MoE
  layers overlap the local shared expert on a side stream with the routed-expert round-trip on
  the main stream: zero-pad to `max(all_rank_num_tokens)`, `allgather`, mask padding rows to
  expert id -1 (eager), run router + routing + NVFP4 quantize + local expert window in chunks of
  `expert_call_tokens`, and `reducescatter[:rows]` before adding `shared`.

**Scope.** Text only and speculation off. The checkpoint's vision encoder and DSpark draft
weights are neither declared nor loaded (`weights.py`). Image / multimodal requests are refused
at admission (`validate_request`) and guarded again in `forward`; speculative metadata is
rejected in `forward`.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any, Optional, cast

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
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather as tp_allgather
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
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
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_indexer_q_side_fused import (  # noqa: E501
    build as build_ix_q_side,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_indexer_q_side_fused import (  # noqa: E501
    cute_dsl_indexer_q_side_fused,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    build as build_ix_topk_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    cute_dsl_radix_topk_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ds_mla_dequant_gather import (  # noqa: E501
    ds_mla_dequant_gather,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ds_mla_rope_append import (
    ds_mla_rope_append,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_decode import (  # noqa: E501
    flash_mla_sparse_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_prefill import (  # noqa: E501
    flash_mla_sparse_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fp8_mqa_logits import (
    fp8_mqa_logits,
    mqa_logits_schedule,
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
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_scaling import (
    ssmax_scaling,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_scaling_fused_q import (  # noqa: E501
    ssmax_scaling_fused_q,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.cute_dsl_allreduce_add_rmsnorm import (  # noqa: E501
    build_workspace as build_lamport_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.cute_dsl_allreduce_add_rmsnorm import (  # noqa: E501
    cute_dsl_allreduce_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (  # noqa: E501
    fp8_prequantized_swap_ab_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.renorm_moe_routing_op import (
    renorm_moe_routing_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.norm.layer_norm import layer_norm
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor.guided_decoder import CapturableGuidedDecoder
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.flash_mla import get_mla_metadata
from tensorrt_llm.logger import logger

from ..common import (
    _CTX_DECODE_ROWS,
    _FLASH_MLA_HEADS,
    _GEN_ATTN_FLASH_MLA,
    _LATENT_LAYOUT,
    _MOE_ACT_SWIGLU,
    _MOE_ROUTING_METHOD,
    _NVFP4_SF_LINEAR,
    _NVFP4_SF_VEC,
    _TOPK_DECODE_COLUMNS,
    _TOPK_DECODE_CUTE_DSL,
    _UNFUSED_GLUE,
    _ctx_host_offsets,
    _ctx_kv_offsets,
    _ctx_workspace_rows,
    _indexer_blocks,
    _moe_scalars,
    _padded_rows,
    _padding_rows,
    _prefill_blocks,
    _prefill_logits_budget,
    _prefill_tiles,
    _rope_tables,
    _step_common,
)
from . import weights as _weights
from .ops.comm.allgather__dep4_ml4 import allgather as dep4_allgather
from .ops.comm.reducescatter__dep4_ml4 import reducescatter as dep4_reducescatter
from .ops.moe.fp4_block_scale_moe_runner__ml4_moe_tp2_ep2 import fp4_block_scale_moe_runner

# fp8_mqa_logits allocates a `[q_rows, kv_rows]` fp32 score matrix per call; the context
# queries are tiled to keep it under the engine's budget (`_prefill_logits_budget`). Context
# steps are not captured.
# capacity: fixed: 1 GiB fp32 tile under attention TP (256 rows at 1048576 keys); 256 MiB tile
# under attention DP (keeps a dep4 rank's free-memory headroom beside the larger replicated
# weights and KV pool).
_PREFILL_LOGITS_CEILING_TP = 1 << 28
_PREFILL_LOGITS_CEILING_DP = 1 << 26

# capacity: fixed: under attention DP, the most gathered tokens one router / routing /
# NVFP4-quantize / expert call takes. At 4 ranks (32 local experts) 4 x 32768 = 131072 rows fit
# in one call when chunked prefill is off, and run in 32768-row chunks when chunked prefill is
# on (bounds the runner workspace beside the larger context workspace).
_EXPERT_CALL_TOKENS = {4: 131072}
_EXPERT_CALL_TOKENS_CHUNKED = {4: 32768}

_TEXT_ONLY_MSG = (
    "mistral_large_4_nvfp4__sm_10x__default serves text only; image and multimodal requests "
    "are not supported on this target"
)


def _carries_media(data: Any) -> bool:
    """Whether a request's or param's multimodal payload carries image/video/embedding media."""
    if not isinstance(data, dict) or not data:
        return False
    for key in ("image", "video", "audio", "multimodal_embedding"):
        val = data.get(key)
        if val is not None:
            if isinstance(val, dict):
                if any(v is not None for v in val.values()):
                    return True
            else:
                return True
    return False


def _layer_views(core: "MistralLarge4DefaultModelingV2") -> list[SimpleNamespace]:
    """Every layer's operands, as the views the entries read: GEMM operands transposed (`.t()`,
    the column-major `[K, N]` cuBLAS and the FP8 GEMM read), the FP8 scale storage transposed to
    the MN-major operand, `wkv_b` split into the absorption pair over this rank's heads, and the
    NVFP4 MoE's call scalars (`_moe_scalars`). `next_norm` is the next layer's input norm, the
    final norm after the last layer. A sharer's absorption pair is its own `wkv_b`; its latent
    is its source's."""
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
                **vars(
                    _moe_scalars(w[p + "isc1"], w[p + "isc2"], w[p + "ws2_13"], w[p + "ws2_2"])
                ),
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


class MistralLarge4DefaultModelingV2(DecoderModel):
    """Unified Mapping-driven core for Mistral-Large-4-1T-A52B-NVFP4 (text-only, spec off)."""

    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        if model_config.spec_config is not None:
            raise ValueError(
                "mistral_large_4_nvfp4__sm_10x__default does not support speculative decoding"
            )

        self.enable_attention_dp = bool(mapping.enable_attention_dp)
        self.tp_rank = mapping.tp_rank
        self.tp_size = mapping.tp_size
        self.tp_group = list(mapping.tp_group)
        self.dp_rank = mapping.tp_rank
        self.dp_group = list(mapping.tp_group)
        self.tp_pg = None
        self.dp_pg = None

        if self.enable_attention_dp:
            world = mapping.world_size
            if world not in _EXPERT_CALL_TOKENS or len(self.dp_group) != world:
                raise ValueError(
                    f"modeling_v2 Mistral Large 4 NVFP4 default attention-DP layout: "
                    f"world_size {world} with attention-DP group of {len(self.dp_group)} ranks; "
                    f"supported world sizes: {sorted(_EXPERT_CALL_TOKENS)}"
                )

        # The attention block's glue: fused entries at every max_seq_len; unfused A/B fallback
        # under TRTLLM_MODELING_V2_UNFUSED_GLUE=1.
        self.unfused_glue = _UNFUSED_GLUE
        # Under attention TP, generation sparse MLA runs CuTe DSL 16-head decode (with
        # `_GEN_ATTN_FLASH_MLA` A/B fallback to FlashMLA's 64-head kernel). Under attention DP,
        # every rank holds all 64 heads and runs FlashMLA directly.
        self.use_flash_mla_gen = self.enable_attention_dp or _GEN_ATTN_FLASH_MLA

        self.num_layers = cfg.num_hidden_layers
        self.hidden = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        attn_tp_size = 1 if self.enable_attention_dp else mapping.tp_size
        self.heads = cfg.num_attention_heads // attn_tp_size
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
        # Routed experts slice along both EP (expert window) and MoE TP (intermediate width):
        # covers tp4 (128 x 1536), tep4/dep4 (32 x 6144), and fallback tp4+moetp2xep2 (64 x 3072).
        self.moe_tp_size = mapping.moe_tp_size
        self.moe_tp_rank = mapping.moe_tp_rank
        self.moe_ep_size = mapping.moe_ep_size
        self.moe_ep_rank = mapping.moe_ep_rank
        self.moe_inter = cfg.moe_intermediate_size // mapping.moe_tp_size
        self.local_experts = self.num_experts // mapping.moe_ep_size
        self.expert_offset = self.local_experts * mapping.moe_ep_rank

        # capacity: max_num_tokens -- the Lamport collective's peer buffers and the MoE
        # autotuner's largest bucket under attention TP.
        self.max_num_tokens = model_config.max_num_tokens
        # The rope tables' first size; grown on the first step to the engine's max_seq_len.
        self.rope_rows = model_config.max_seq_len or cfg.max_position_embeddings

        self.w = _weights.MODEL_WEIGHTS.declare(_weights.MODEL_WEIGHTS.dims(self))

        self._rope: SimpleNamespace | None = None
        self._derived_for = None
        self._ix_k = None
        self._ix_k_checked = False
        self._ix_q = None
        self._mla_decode = None
        self._lamport = None
        self._side_stream: torch.cuda.Stream | None = None
        self._pool_row: list[int] = []
        self._stride_factor = 0
        self._max_ctx_len = 0
        # The engine's sizes, fixed on the first step (`_derive_first_step`).
        self.prefill_logits_budget = 0
        self.ctx_workspace_rows = 0
        self.expert_call_tokens = 0
        self.expert_tune_tokens = 0
        # The decode top-k's handle, built on the first step at a scorer width it serves.
        self._ix_topk = None
        self._prefill: PrefillTarget | None = None
        self._decode: DecodeTarget | None = None

    def initialize_dummy_state(self, low: float, high: float, seed: int) -> None:
        """Fill packed UE8M0 FP8 weight scales (`int32`) skipped by `initialize_dummy_weights`."""
        for param in self.w.values():
            if param.dtype == torch.int32:
                param.data.fill_(0x7F7F7F7F)

    def post_load_weights(self) -> None:
        """Derive what the weights fix, build the kernels and collectives, then the targets.

        Named for the shell hook that drives it. Everything compiles here or on the first
        (eager) step: a first compile inside a CUDA-graph capture breaks the graph. The side
        stream (under attention DP) is made here too so graph capture can fork to it.
        """
        dev = torch.cuda.current_device()
        self.build_kernels(dev)
        mapping = self.model_config.mapping
        boxed_pg = mapping.tp_group_pg.boxed() if mpi_disabled() else None
        if self.enable_attention_dp:
            self._side_stream = torch.cuda.Stream(device=dev)
            self.dp_pg = boxed_pg
        else:
            # Collective: every rank builds it with the same arguments. The peer buffers hold
            # the whole token budget, so one workspace serves every closing collective.
            self._lamport = build_lamport_workspace(
                self.hidden, self.eps, self.max_num_tokens, self.tp_rank, self.tp_size
            )
            self.tp_pg = boxed_pg
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)

    def build_kernels(self, dev: int) -> None:
        """The rank-local derivations: the rope tables, the indexer q side for unfused glue,
        and (under attention TP) the CuTe DSL sparse decode at this rank's heads."""
        self._rope = _rope_tables(
            self.model_config.pretrained_config,
            self.w["lerope_alpha"],
            self.rope_rows,
            self.w["final_norm"].dtype,
            self.w["final_norm"].device,
        )
        if self.unfused_glue:
            # The checkpoint's rope is interleaved (GPT-J) for the indexer too.
            self._ix_q = build_ix_q_side(dev, is_neox=False)
        self._mla_decode = (
            None if self.use_flash_mla_gen else build_ds_mla_decode(dev, num_heads=self.heads)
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
        ceiling = _PREFILL_LOGITS_CEILING_DP if self.enable_attention_dp else _PREFILL_LOGITS_CEILING_TP
        self.prefill_logits_budget = _prefill_logits_budget(
            md.max_num_tokens, md.max_seq_len, ceiling
        )
        self.ctx_workspace_rows = _ctx_workspace_rows(md)
        if self.enable_attention_dp:
            calls = (
                _EXPERT_CALL_TOKENS_CHUNKED
                if md.runtime_features.chunked_prefill
                else _EXPERT_CALL_TOKENS
            )
            self.expert_call_tokens = calls[len(self.dp_group)]
            # capacity: max_num_tokens -- the MoE autotuner's largest bucket: every rank's
            # max_num_tokens gathered, capped at one call.
            self.expert_tune_tokens = min(
                self.expert_call_tokens, len(self.dp_group) * md.max_num_tokens
            )
            logger.info(
                f"modeling_v2 Mistral Large 4 NVFP4 default (attention-DP): sized from the "
                f"engine: prefill logits budget {self.prefill_logits_budget}, context workspace "
                f"{self.ctx_workspace_rows} rows, expert calls of {self.expert_call_tokens} rows"
            )
        else:
            self.expert_tune_tokens = self.max_num_tokens
            logger.info(
                f"modeling_v2 Mistral Large 4 NVFP4 default (attention-TP, "
                f"moe_ep={self.moe_ep_size}, moe_tp={self.moe_tp_size}): sized from the engine: "
                f"prefill logits budget {self.prefill_logits_budget}, context workspace "
                f"{self.ctx_workspace_rows} rows"
            )
        # The decode selector, by the scorer's column count: cute_dsl_radix_topk_decode's
        # handle (built once) at a width it serves, else none and the trtllm op selects.
        lo, hi = _TOPK_DECODE_COLUMNS
        if not (_TOPK_DECODE_CUTE_DSL and lo <= self._max_ctx_len <= hi):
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
        self._derived_for = md.kv_cache_manager

    def _select_target(self, attn_metadata) -> "PrefillTarget | DecodeTarget":
        """Which target runs this step: one host-side integer read. A mixed batch goes to
        prefill, so prefill is the general case and decode the specialization that may assume
        it has no context rows. Under attention DP, ranks may pick different targets in one
        step: both issue the same MoE collectives."""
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
        """Derive what the first step fixes, then route to PrefillTarget or DecodeTarget."""
        if kwargs.get("spec_metadata") is not None:
            raise ValueError(
                "mistral_large_4_nvfp4__sm_10x__default does not support speculative decoding"
            )
        self._derive_first_step(attn_metadata)
        return self._select_target(attn_metadata).forward(
            attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            lora_params=lora_params,
            **kwargs,
        )


class _MistralLarge4TargetBase:
    """Shared layer building blocks for `PrefillTarget` and `DecodeTarget`.

    Layout choices (`enable_attention_dp`, `use_flash_mla_gen`, `unfused_glue`) are fixed once
    on `core` at construction.
    """

    def __init__(self, core: MistralLarge4DefaultModelingV2) -> None:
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
        raise NotImplementedError

    def _linear_fp8(self, x: torch.Tensor, w: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        """`x @ w.T`: bf16 activation quantized 1x128 with power-of-two UE8M0 scales, then
        DeepGEMM block-scale GEMM against load-time UE8M0 weight scales."""
        codes, scale = fp8_quantize_1x128_packed_ue8m0(x)
        return fp8_prequantized_swap_ab_gemm(codes, scale, w, w_s, torch.bfloat16, True)

    def _latent(self, x: torch.Tensor, L: SimpleNamespace, nope_lat: torch.Tensor | None):
        """`[RMSNorm(c_kv) | k_pe]`, 576 wide: a RoPE owner's kv_a row, normalized in place; a
        NoPE owner's 512-wide latent normalized into `nope_lat`, whose rope key stays zero."""
        core = self.core
        kv = cublas_mm(x, L.wkv_a)
        if core.unfused_glue:
            c_kv = flashinfer_rmsnorm(kv[:, : core.kv_lora], L.kv_norm, core.eps)
            if L.rope:
                k_pe = kv[:, core.kv_lora :]
            else:
                k_pe = torch.zeros([kv.shape[0], core.rope_dim], dtype=kv.dtype, device=kv.device)
            return torch.cat([c_kv, k_pe], dim=-1)
        if L.rope:
            c_kv = kv[:, : core.kv_lora]
            flashinfer_rmsnorm(c_kv, L.kv_norm, core.eps, out=c_kv)
            return kv
        flashinfer_rmsnorm(kv, L.kv_norm, core.eps, out=nope_lat[:, : core.kv_lora])
        return nope_lat

    def _dense_mlp(self, o: torch.Tensor, L: SimpleNamespace) -> torch.Tensor:
        """SwiGLU MLP on this rank's slice (TP) or whole width (DP): dense layer 0 or shared
        expert."""
        act = flashinfer_silu_and_mul(self._linear_fp8(o, L.mlp_gu, L.mlp_gu_s))
        return self._linear_fp8(act, L.mlp_dn, L.mlp_dn_s)

    def _mlp_tp(self, o: torch.Tensor, L: SimpleNamespace) -> torch.Tensor:
        """Attention-TP MLP partial sum: dense SwiGLU slice on layer 0; on MoE layers this
        rank's routed-expert slice (`local_experts x moe_inter`) plus shared-expert slice.
        Covers `tp4` (128 x 1536), `tep4` (32 x 6144), and `tp4 + moe_tp2 x moe_ep2` (64 x 3072)
        with one call; the closing Lamport all-reduce sums every rank's partial."""
        core = self.core
        shared = self._dense_mlp(o, L)
        m = L.moe
        if m is None:
            return shared
        logits = cublas_mm(o, m.router, None, torch.float32)
        ids, weights = renorm_moe_routing_op(logits, core.topk, torch.bfloat16)
        # One NVFP4 quantization under the layer's static scale serves every expert slice on
        # every rank: the ranks' partials sum across EP windows and MoE-TP width slices alike.
        xq, xs = fp4_quantize(o, m.gscale, _NVFP4_SF_VEC, False, _NVFP4_SF_LINEAR)
        routed = fp4_block_scale_moe_runner(
            None, None, xq, xs.view(torch.float8_e4m3fn), m.fc1_w, m.fc1_s, None, None, None,
            None, m.fc2_w, m.fc2_s, None, m.out1, m.out1_gate, m.out2, core.num_experts,
            core.topk, None, None, core.moe_inter, core.expert_offset, core.local_experts, None,
            _MOE_ROUTING_METHOD, True, _MOE_ACT_SWIGLU, topk_weights=weights, topk_ids=ids,
            tune_max_num_tokens=core.expert_tune_tokens,
        )[0]  # fmt: skip
        return torch.add(routed, shared)

    def _moe_dp(
        self,
        o: torch.Tensor,
        L: SimpleNamespace,
        padded: int,
        pad_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attention-DP MoE layer on this rank's own rows: shared expert overlapped on the side
        stream beside the routed experts gathered across all DP ranks and reduce-scattered back.

        Rows are zero-padded to `padded = max(all_rank_num_tokens)` and gathered before the
        router so every rank routes identical `world_size * padded` rows. Padding rows take
        expert id -1 after routing (in eager steps where ranks differ) so no expert GEMM
        computes them; their output rows come back +0.0 and are sliced away by `[:rows]`."""
        core = self.core
        m = L.moe
        rows = o.shape[0]
        side = core._side_stream
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            shared = self._dense_mlp(o, L)
        o_pad = o if rows == padded else nn.functional.pad(o, [0, 0, 0, padded - rows])
        o_all = dep4_allgather(o_pad, None, core.dp_group, core.dp_pg)
        total = o_all.shape[0]
        call = core.expert_call_tokens
        routed_all = None if total <= call else torch.empty_like(o_all)
        for lo in range(0, total, call):
            hi = min(lo + call, total)
            x = o_all[lo:hi]
            logits = cublas_mm(x, m.router, None, torch.float32)
            ids, weights = renorm_moe_routing_op(logits, core.topk, torch.bfloat16)
            if pad_rows is not None:
                ids.masked_fill_(pad_rows[lo:hi, None], -1)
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
        routed = dep4_reducescatter(routed_all, None, core.dp_group, core.dp_pg)[:rows]
        main.wait_stream(side)
        return torch.add(routed, shared)

    def _run_layers_tp(self, step, x, residual, pos, req_idx, topk_buf, scratch, **attn_kw):
        """Attention-TP 72-layer loop: fused Lamport allreduce+add+rmsnorm after `wo` and MLP."""
        core = self.core
        for L in self._layers:
            attn_out = self._attention(step, L, x, pos, req_idx, topk_buf, scratch, **attn_kw)
            partial = self._linear_fp8(attn_out, L.wo, L.wo_s)
            o = cute_dsl_allreduce_add_rmsnorm(
                partial, residual, L.ffn_norm, torch.empty_like(partial), core._lamport
            )
            mlp = self._mlp_tp(o, L)
            x = cute_dsl_allreduce_add_rmsnorm(
                mlp, residual, L.next_norm, torch.empty_like(mlp), core._lamport
            )
        return x

    def _run_layers_dp(
        self, step, x, residual, pos, req_idx, topk_buf, scratch, padded, pad_rows, **attn_kw
    ):
        """Attention-DP 72-layer loop: local add+rmsnorm after `wo`, DP gather/reduce-scatter
        MoE on layers 1..71, local add+rmsnorm after MLP."""
        core = self.core
        for L in self._layers:
            attn_out = self._attention(step, L, x, pos, req_idx, topk_buf, scratch, **attn_kw)
            residual = torch.add(residual, self._linear_fp8(attn_out, L.wo, L.wo_s))
            o = flashinfer_rmsnorm(residual, L.ffn_norm, core.eps)
            mlp = (
                self._dense_mlp(o, L)
                if L.moe is None
                else self._moe_dp(o, L, padded, pad_rows)
            )
            residual = torch.add(residual, mlp)
            x = flashinfer_rmsnorm(residual, L.next_norm, core.eps)
        return x


class PrefillTarget(_MistralLarge4TargetBase):
    """The general case: context rows, and possibly generation rows behind them."""

    # The held context workspace, bf16 [core.ctx_workspace_rows, 576]: allocated on the first
    # context step and held from then on (`_ctx_workspace`).
    _ws_buf: torch.Tensor | None = None
    # The indexer's prefill top-k scratch (`gvr_workspace`, 20 MiB): allocated on the first
    # context step that selects and held, used on the main stream only (`_select_ctx`).
    _gvr_ws: torch.Tensor | None = None

    def step_args(self, md: TrtllmAttentionMetadata) -> dict:
        """The common batch state plus context offsets, indexer windows/chunks, and (for
        attention DP) `all_rank_num_tokens`."""
        core = self.core
        step = _step_common(
            md, core.indexer_layers, include_all_rank_num_tokens=core.enable_attention_dp
        )
        ctx = md.num_contexts
        if core.enable_attention_dp:
            assert md.indexer_prefill_q_split is None, (
                f"the indexer's prefill queries are split across ranks "
                f"({md.indexer_prefill_q_split}); attention-DP selects every context row itself"
            )
        step.update(
            num_contexts=ctx,
            num_ctx_tokens=md.num_ctx_tokens,
            seq_lens=md.seq_lens,
            skip_ctx=bool(md.skip_indexer_for_ctx_reqs),
            cu_seqlen_ks=md.cu_seqlen_ks,
            cu_seqlen_ke=md.cu_seqlen_ke,
            indexer_prefill_chunks=md.indexer_prefill_chunks,
            indexer_prefill_q_split=md.indexer_prefill_q_split,
            num_ctx_kv_tokens=md.num_ctx_kv_tokens,
            slot_mapping_fp8_fullkv=md.slot_mapping_fp8_fullkv,
            slot_mapping_scale_fullkv=md.slot_mapping_scale_fullkv,
            **_ctx_kv_offsets(md, ctx),
            **_ctx_host_offsets(md, ctx),
        )
        if not core.enable_attention_dp:
            step["indexer_blocks"] = _indexer_blocks(md.indexer_prefill_chunks, step)
        return step

    def _indexer(self, step, x, pos, L, topk_buf, tc: int, skip_ctx: bool, skip_gen: bool):
        """Append this step's keys to the layer's key pool; select `index_topk` positions per
        row into `topk_buf` for phases the engine did not skip."""
        core = self.core
        ix = L.indexer
        rows = x.shape[0]
        table = core._rope.indexer if ix.rope else core._rope.identity
        kw = cublas_mm(x, ix.wk_wp)
        k = kw[:, : core.idx_dim].contiguous()
        k_pool = step["ix_pools"][L.index]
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
        qn = layer_norm(x, ix.q_norm_w, ix.q_norm_b, core.idx_eps)
        q = torch.reshape(self._linear_fp8(qn, ix.wq_b, ix.wq_b_s), [rows, core.idx_heads, -1])
        q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
        weights = torch.empty([rows, core.idx_heads], dtype=torch.float32, device=x.device)
        if core.unfused_glue:
            q = ssmax_scaling(q, pos, ix.ssmax_s, ix.ssmax_b)
            q_fp8, weights = cute_dsl_indexer_q_side_fused(
                q, pos, table, kw[:, core.idx_dim :].float().contiguous(), core.idx_weight_scale,
                q_fp8, weights, is_neox=False, compiled=core._ix_q,
            )  # fmt: skip
        else:
            # SSMax, rope, e4m3 and the head weights (read in place out of `kw`) in one launch.
            q_fp8, weights = ssmax_indexer_q_side_fused(
                q, pos, ix.ssmax_s, ix.ssmax_b, table, kw[:, core.idx_dim :],
                core.idx_weight_scale, q_fp8, weights,
            )  # fmt: skip
        if tc and not skip_ctx:
            self._select_ctx(step, k_pool, q_fp8, weights, topk_buf, tc)
            if not core.enable_attention_dp:
                q_split = step["indexer_prefill_q_split"]
                if q_split is not None:
                    q_begin, q_end, q_sizes = q_split
                    topk_buf[:tc].copy_(
                        tp_allgather(topk_buf[q_begin:q_end], q_sizes, core.tp_group, core.tp_pg)
                    )
        gen = rows - tc
        if gen and not skip_gen:
            ctx = step["num_contexts"]
            num_gens = step["num_seqs"] - ctx
            assert gen % num_gens == 0, (gen, num_gens)
            next_n = gen // num_gens
            kv_lens = step["kv_lens_cuda"][ctx : ctx + num_gens]
            logits = cute_dsl_fp8_paged_mqa_logits(
                torch.reshape(q_fp8[tc:], [num_gens, next_n, core.idx_heads, core.idx_dim]),
                k_pool,
                weights[tc:],
                kv_lens,
                step["indexer_k_cache_block_offsets"][ctx : ctx + num_gens],
                step["scheduler_metadata_buffer"],
                core._max_ctx_len,
            )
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
        """The step's indexer scoring plan, shared across all 44 full-indexer layers in one step."""
        core = self.core
        plan = []
        if core.enable_attention_dp:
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
                        for lo, hi in _prefill_tiles(
                            token_start, token_end, n_k, core.prefill_logits_budget
                        ):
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

        for block in step["indexer_blocks"]:
            n_k = block.k_token_end - block.k_token_start
            if block.token_end <= block.token_start:
                continue
            tiles = []
            if n_k > 0:
                for lo, hi in _prefill_tiles(
                    block.token_start, block.token_end, n_k, core.prefill_logits_budget
                ):
                    ks = block.cu_seqlen_ks[lo - block.token_start : hi - block.token_start]
                    ke = block.cu_seqlen_ke[lo - block.token_start : hi - block.token_start]
                    tiles.append((lo, hi, ks, ke, mqa_logits_schedule(ks, ke, n_k, heads)))
            plan.append(
                SimpleNamespace(
                    token_start=block.token_start,
                    token_end=block.token_end,
                    k_token_start=block.k_token_start,
                    n_k=n_k,
                    tiles=tiles,
                )
            )
        return plan

    def _select_ctx(self, step, k_pool, q_fp8, weights, topk_buf, tc: int) -> None:
        """Select window-local top-`index_topk` positions for context rows via tiled
        `fp8_mqa_logits` + `cute_dsl_gvr_topk_prefill`."""
        core = self.core
        plan = step.get("ix_plan")
        if plan is None:
            plan = step["ix_plan"] = self._ix_plan(step, tc, q_fp8.shape[1])
        if self._gvr_ws is None:
            self._gvr_ws = gvr_workspace(q_fp8.device)
            t0 = time.monotonic()
            calls = gvr_warmup(
                core.idx_topk, core._max_ctx_len, core.prefill_logits_budget, q_fp8.device,
                self._gvr_ws,
            )  # fmt: skip
            logger.info(
                f"modeling_v2 Mistral Large 4 NVFP4 default: indexer prefill top-k compiled "
                f"for this engine's tiles ({calls} warm calls, {time.monotonic() - t0:.1f} s)"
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
                    q_fp8[lo:hi], (ck, cs), weights[lo:hi], ks, ke, schedule_meta=schedule
                )
                cute_dsl_gvr_topk_prefill(
                    logits, ks, ke, topk_buf[lo:hi], core.idx_topk, self._gvr_ws
                )
                del logits

    def _attn_ctx(self, step, L, fused_q, lat_out, req_idx, topk_buf, ctx):
        """Sparse MLA over context rows into `lat_out`: workspace bf16 sparse prefill when
        context KV fits the held workspace, else sub-batched FlashMLA sparse fp8 decode."""
        core = self.core
        tc = fused_q.shape[0]
        src = L.kv_source
        if ctx.ws_buf is None:
            slots = convert_req_index_to_global(
                req_idx[:tc], step["block_table"], topk_buf[:tc], step["tokens_per_block"],
                core.idx_topk, core._stride_factor, core._pool_row[src],
            )  # fmt: skip
            for lo, hi in ctx.sub_batches:
                assert hi - lo <= _CTX_DECODE_ROWS, (lo, hi)
                flash_mla_sparse_decode(
                    fused_q[lo:hi], step["latent_kv"], slots[lo:hi], ctx.sched[hi - lo],
                    core.softmax_scale, lat_out[lo:hi],
                )  # fmt: skip
            return
        ws = ctx.ws.get(src)
        if ws is None:
            keep = core.shared_source[src] and ctx.kept is not None
            ws = ds_mla_dequant_gather(
                step["latent_pool"], core._pool_row[src], ctx.kv_req, ctx.kv_pos,
                step["block_table"], ctx.kept if keep else ctx.ws_buf,
            )  # fmt: skip
            if keep:
                ctx.ws[src] = ws
        sel = topk_buf[:tc]
        idx = torch.where(sel >= 0, sel + ctx.ws_off[req_idx[:tc]][:, None], sel)
        flash_mla_sparse_prefill(fused_q, ws, idx.to(torch.int32), core.softmax_scale, lat_out)

    def _attn_gen(self, step, L, fused_q, lat_out, slots, sched):
        """Sparse MLA over the generation rows of a mixed step into `lat_out`."""
        core = self.core
        if core.use_flash_mla_gen:
            flash_mla_sparse_decode(
                fused_q, step["latent_kv"], slots, sched, core.softmax_scale, lat_out
            )
        else:
            cute_dsl_ds_mla_sparse_decode(
                fused_q, step["latent_kv"], slots, core.softmax_scale, lat_out,
                compiled=core._mla_decode,
            )  # fmt: skip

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

    def _scratch(self, rows: int, dtype, dev) -> SimpleNamespace:
        """Per-step scratch: 64-head absorbed query (this rank's heads first, remaining zeroed
        for FlashMLA prefill), attention output, latent output, NoPE latent buffer, and optional
        FlashMLA decode scheduler."""
        core = self.core
        bf16 = dict(dtype=dtype, device=dev)
        return SimpleNamespace(
            attn_out=torch.empty([rows, core.heads * core.v_dim], **bf16),
            fused_q=torch.zeros([rows, _FLASH_MLA_HEADS, core.lat_dim], **bf16),
            lat_out=torch.empty([rows, core.heads, core.kv_lora], **bf16),
            nope_lat=None if core.unfused_glue else torch.zeros([rows, core.lat_dim], **bf16),
            sched=get_mla_metadata()[0] if core.use_flash_mla_gen else None,
        )

    def _ctx_workspace(self, step, tc: int, dev) -> SimpleNamespace:
        """Context-row path chosen once on host ints from the step's context KV count."""
        n_kv = step["ctx_cached_tokens"] + step["num_ctx_tokens"]
        if self._ws_buf is None:
            self._ws_buf = torch.empty(
                [self.core.ctx_workspace_rows, self.core.lat_dim], dtype=torch.bfloat16, device=dev
            )
            logger.info(
                f"modeling_v2 Mistral Large 4 NVFP4 default: context workspace held, "
                f"{self._ws_buf.shape[0]} rows x {self.core.lat_dim} bf16 "
                f"({self._ws_buf.nbytes / 2**20:.0f} MiB)"
            )
        held = self._ws_buf.shape[0]
        if n_kv > held:
            bounds = [(lo, min(lo + _CTX_DECODE_ROWS, tc)) for lo in range(0, tc, _CTX_DECODE_ROWS)]
            return SimpleNamespace(
                ws_buf=None,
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
        return SimpleNamespace(
            kv_req=kv_req,
            kv_pos=kv_pos,
            ws_off=cu[:-1],
            ws_buf=self._ws_buf[:n_kv],
            kept=self._ws_buf[n_kv : 2 * n_kv] if keep else None,
            ws={},
        )

    def _attention(self, step, L, x, pos, req_idx, topk_buf, s, *, ctx, tc, skip_ctx, skip_gen):
        """One layer's attention block, context and generation rows, into `s.attn_out`."""
        core = self.core
        rows = x.shape[0]
        q = self._linear_fp8(x, L.wq, L.wq_s)
        q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
        fq = s.fused_q[:, : core.heads]
        if core.unfused_glue:
            q3 = ssmax_scaling(q3, pos, L.ssmax_s, L.ssmax_b)
            if L.rope:
                fq[..., core.kv_lora :].copy_(q3[..., L.nope :])
            else:
                fq[..., core.kv_lora :].zero_()
        else:
            ssmax_scaling_fused_q(
                q3, pos, L.ssmax_s, L.ssmax_b, q3, fq[..., core.kv_lora :], L.rope
            )
        if L.indexer is not None:
            self._indexer(step, x, pos, L, topk_buf, tc, skip_ctx, skip_gen)
        bmm_out(
            torch.transpose(q3[..., : L.nope], 0, 1), L.k_b,
            torch.transpose(fq[..., : core.kv_lora], 0, 1),
        )  # fmt: skip
        if L.owner:
            ds_mla_rope_append(
                self._latent(x, L, s.nope_lat), fq, pos, core._rope.indexer, req_idx,
                step["block_table"], step["latent_pool"], core._pool_row[L.index], L.rope,
            )  # fmt: skip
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
        scratch = self._scratch(rows, h.dtype, dev)
        ctx = self._ctx_workspace(step, tc, dev) if tc else None

        x = flashinfer_rmsnorm(h, self._norm0, core.eps)
        residual = h
        attn_kw = dict(ctx=ctx, tc=tc, skip_ctx=skip_ctx, skip_gen=skip_gen)
        if core.enable_attention_dp:
            padded = _padded_rows(core, step, rows)
            pad_rows = _padding_rows(step["all_rank_num_tokens"], padded, dev)
            return self._run_layers_dp(
                step, x, residual, pos, req_idx, topk_buf, scratch, padded, pad_rows, **attn_kw
            )
        return self._run_layers_tp(step, x, residual, pos, req_idx, topk_buf, scratch, **attn_kw)


class DecodeTarget(_MistralLarge4TargetBase):
    """Generation-only steps (one query row per sequence, speculation off); CUDA-graph captured.

    Under attention DP, MoE layers issue the same collectives at the same sizes as
    `PrefillTarget` so a decoding rank synchronizes cleanly beside a prefilling peer."""

    def step_args(self, md: TrtllmAttentionMetadata) -> dict:
        """The common batch state (plus `all_rank_num_tokens` under attention DP)."""
        core = self.core
        step = _step_common(
            md, core.indexer_layers, include_all_rank_num_tokens=core.enable_attention_dp
        )
        step.update(num_contexts=0, num_ctx_tokens=0)
        return step

    def _indexer(self, step, x, pos, L, topk_buf, skip_gen: bool):
        """Append this step's keys to the layer's key pool; unless skipped, score paged keys
        and select `index_topk` positions per row into `topk_buf`."""
        core = self.core
        ix = L.indexer
        rows = x.shape[0]
        table = core._rope.indexer if ix.rope else core._rope.identity
        kw = cublas_mm(x, ix.wk_wp)
        k = kw[:, : core.idx_dim].contiguous()
        k_pool = step["ix_pools"][L.index]
        k_pool = cute_dsl_indexer_k_cache_update(
            k, ix.k_norm_w, ix.k_norm_b, pos, table.view(-1, 2, core.rope_dim // 2), k_pool,
            step["slot_mapping_fp8"], step["slot_mapping_scale"], rows,
            is_neox=False, compiled=core._ix_k[k_pool.is_contiguous()], validate=False,
        )  # fmt: skip
        if skip_gen:
            return
        qn = layer_norm(x, ix.q_norm_w, ix.q_norm_b, core.idx_eps)
        q = torch.reshape(self._linear_fp8(qn, ix.wq_b, ix.wq_b_s), [rows, core.idx_heads, -1])
        q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
        weights = torch.empty([rows, core.idx_heads], dtype=torch.float32, device=x.device)
        if core.unfused_glue:
            q = ssmax_scaling(q, pos, ix.ssmax_s, ix.ssmax_b)
            q_fp8, weights = cute_dsl_indexer_q_side_fused(
                q, pos, table, kw[:, core.idx_dim :].float().contiguous(), core.idx_weight_scale,
                q_fp8, weights, is_neox=False, compiled=core._ix_q,
            )  # fmt: skip
        else:
            q_fp8, weights = ssmax_indexer_q_side_fused(
                q, pos, ix.ssmax_s, ix.ssmax_b, table, kw[:, core.idx_dim :],
                core.idx_weight_scale, q_fp8, weights,
            )  # fmt: skip
        num_gens = step["num_seqs"]
        next_n = rows // num_gens
        kv_lens = step["kv_lens_cuda"][:num_gens]
        logits = cute_dsl_fp8_paged_mqa_logits(
            torch.reshape(q_fp8, [num_gens, next_n, core.idx_heads, core.idx_dim]),
            k_pool,
            weights,
            kv_lens,
            step["indexer_k_cache_block_offsets"][:num_gens],
            step["scheduler_metadata_buffer"],
            core._max_ctx_len,
        )
        if next_n != 1 or core._ix_topk is None:
            indexer_topk_decode(
                logits, kv_lens, topk_buf, next_n, core.idx_topk, 1, step["radix_aux_indices"],
                step["radix_aux_logits"],
            )  # fmt: skip
        else:
            cute_dsl_radix_topk_decode(logits, kv_lens, topk_buf, next_n=1, compiled=core._ix_topk)

    def _scratch(self, rows: int, dtype, dev) -> SimpleNamespace:
        """Per-step decode scratch: unpadded `[rows, 16, 576]` under CuTe DSL attention TP,
        or 64-head `[rows, 64, 576]` (exact for DP4, zero-padded for FlashMLA A/B fallback)."""
        core = self.core
        bf16 = dict(dtype=dtype, device=dev)
        if core.use_flash_mla_gen:
            fused_q = torch.zeros([rows, _FLASH_MLA_HEADS, core.lat_dim], **bf16)
        else:
            fused_q = torch.empty([rows, core.heads, core.lat_dim], **bf16)
        return SimpleNamespace(
            attn_out=torch.empty([rows, core.heads * core.v_dim], **bf16),
            fused_q=fused_q,
            nope_lat=None if core.unfused_glue else torch.zeros([rows, core.lat_dim], **bf16),
            lat_out=(
                torch.empty([rows, core.heads, core.kv_lora], **bf16)
                if core.unfused_glue or not core.use_flash_mla_gen
                else None
            ),
            sched=get_mla_metadata()[0] if core.use_flash_mla_gen else None,
        )

    def _attention(self, step, L, x, pos, req_idx, topk_buf, s, *, skip_gen: bool):
        """One layer's decode attention block into `s.attn_out`."""
        core = self.core
        rows = x.shape[0]
        q = self._linear_fp8(x, L.wq, L.wq_s)
        q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
        fq = s.fused_q[:, : core.heads]
        if core.unfused_glue:
            q3 = ssmax_scaling(q3, pos, L.ssmax_s, L.ssmax_b)
            if L.rope:
                fq[..., core.kv_lora :].copy_(q3[..., L.nope :])
            else:
                fq[..., core.kv_lora :].zero_()
        else:
            ssmax_scaling_fused_q(
                q3, pos, L.ssmax_s, L.ssmax_b, q3, fq[..., core.kv_lora :], L.rope
            )
        if L.indexer is not None:
            self._indexer(step, x, pos, L, topk_buf, skip_gen)
        slots = convert_req_index_to_global(
            req_idx, step["block_table"], topk_buf, step["tokens_per_block"], core.idx_topk,
            core._stride_factor, core._pool_row[L.kv_source],
        )  # fmt: skip
        bmm_out(
            torch.transpose(q3[..., : L.nope], 0, 1), L.k_b,
            torch.transpose(fq[..., : core.kv_lora], 0, 1),
        )  # fmt: skip
        if L.owner:
            ds_mla_rope_append(
                self._latent(x, L, s.nope_lat), fq, pos, core._rope.indexer, req_idx,
                step["block_table"], step["latent_pool"], core._pool_row[L.index], L.rope,
            )  # fmt: skip
        if core.use_flash_mla_gen and core.unfused_glue:
            lat = flash_mla_sparse_decode(
                s.fused_q, step["latent_kv"], slots, s.sched, core.softmax_scale, s.lat_out
            )
        elif core.use_flash_mla_gen:
            lat = flash_mla_sparse_decode(
                s.fused_q, step["latent_kv"], slots, s.sched, core.softmax_scale, None
            )[:, : core.heads]
        else:
            cute_dsl_ds_mla_sparse_decode(
                s.fused_q, step["latent_kv"], slots, core.softmax_scale, s.lat_out,
                compiled=core._mla_decode,
            )  # fmt: skip
            lat = s.lat_out
        bmm_out(
            torch.transpose(lat, 0, 1),
            L.v_b_t,
            torch.transpose(torch.reshape(s.attn_out, [rows, core.heads, core.v_dim]), 0, 1),
        )
        return s.attn_out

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
        scratch = self._scratch(rows, h.dtype, dev)

        x = flashinfer_rmsnorm(h, self._norm0, core.eps)
        residual = h
        if core.enable_attention_dp:
            padded = _padded_rows(core, step, rows)
            # Captured decode graphs run only when every DP rank decodes at the same batch
            # size, so a capture pads nothing and avoids a host->device tensor creation.
            pad_rows = (
                None
                if torch.cuda.is_current_stream_capturing()
                else _padding_rows(step["all_rank_num_tokens"], padded, dev)
            )
            return self._run_layers_dp(
                step, x, residual, pos, req_idx, topk_buf, scratch, padded, pad_rows,
                skip_gen=skip_gen,
            )  # fmt: skip
        return self._run_layers_tp(
            step, x, residual, pos, req_idx, topk_buf, scratch, skip_gen=skip_gen
        )


class ModelingV2MistralLarge4Nvfp4Sm10xDefault(
    DecoderModelForCausalLM[MistralLarge4DefaultModelingV2, PretrainedConfig]
):
    """Causal-LM shell for `mistral_large_4_nvfp4__sm_10x__default` (text only, spec off)."""

    # The engine builds this owner-only fp8_ds_mla latent pool in place of the DSA V2 manager
    # it resolves for the checkpoint's sparse attention config.
    runtime_hooks = RuntimeHooks(kv_cache_manager_cls=MistralLarge4CacheManager)

    def __init__(self, model_config: ModelConfig):
        cfg = model_config.pretrained_config
        super().__init__(
            MistralLarge4DefaultModelingV2(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        self.softcap = float(cfg.softmax_tanh_gating)
        self.spec_config = None
        self.draft_model = None
        self.draft_config = None
        self.spec_worker = None

    def set_guided_decoder(self, guided_decoder: CapturableGuidedDecoder) -> bool:
        del guided_decoder
        return False

    @property
    def multimodal_token_ids(self) -> Optional[torch.Tensor]:
        return None

    def validate_request(self, request: Any) -> None:
        """Admission check run by `PyExecutor._validate_request`: reject image / multimodal
        requests before scheduling so only that request fails."""
        if _carries_media(getattr(request, "py_multimodal_data", None)):
            raise ValueError(_TEXT_ONLY_MSG)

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
        """Forward trunk + LM head + fp32 tanh soft-cap (30.0); reject media and speculation."""
        if spec_metadata is not None:
            raise ValueError(
                "mistral_large_4_nvfp4__sm_10x__default does not support speculative decoding"
            )
        # Backstop only: `validate_request` refuses media at admission.
        if any(
            _carries_media(getattr(p, "multimodal_data", None))
            for p in (kwargs.get("multimodal_params") or ())
        ):
            raise ValueError(_TEXT_ONLY_MSG)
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

    def load_weights(self, weights, *args, **kwargs):
        _weights.MODEL_WEIGHTS.load(self, weights)

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        _weights.MODEL_WEIGHTS.load_checkpoint(self, checkpoint_dir)

    def post_load_weights(self):
        super().post_load_weights()
        self.model.post_load_weights()
        if step_contract_enabled():
            m = self.model_config.mapping
            logger.info(
                "modeling_v2 loaded target=%s class=%s rank=%d world=%d "
                "attn_dp=%s lm_head_tp_in_adp=%s moe_ep=%d moe_tp=%d",
                __name__.rsplit(".", 1)[0],
                type(self).__name__,
                m.rank,
                m.world_size,
                m.enable_attention_dp,
                m.enable_lm_head_tp_in_adp,
                m.moe_ep_size,
                m.moe_tp_size,
            )
