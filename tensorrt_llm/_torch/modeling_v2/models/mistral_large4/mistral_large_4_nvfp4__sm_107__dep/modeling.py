# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: mistral-large-4-nvfp4 / sm_107 / dep, native text and image inference.

72 layers, hidden 6144, 64 query heads, MLA without q-LoRA and DeepSeek Sparse Attention
(44 full indexer layers, top-2048). Attention is data parallel over 4 or 8 ranks; routed
experts (128 total, NVFP4 W4A4, top-4 softmax renormalized) are expert parallel (32/rank
at dep4, 16/rank at dep8). All FP8 linears run via Rubin MXFP8 kernels.

Context path:
- CuTe DSL tcgen05 FP8 MQA prefill scorer (`cute_dsl_fp8_mqa_logits`) with wave-sized
  tiles and GVR prefill top-k (`cute_dsl_gvr_topk_prefill`);
- Tiled latent dequant gather (`ds_mla_dequant_gather_tiled`) into a bounded context
  workspace up to 2**20 rows, request grouping with `convert_req_index_to_workspace`,
  per-group zero-copy V-up, and freeing attention scratch before MoE.

Decode path:
- `flashinfer_fused_add_rmsnorm` fusing attention residual add into `ffn_norm`;
- In-place strided `cute_dsl_indexer_k_cache_update`, fused `layer_norm_fp8_block_scale_linear`,
  `mla_v_up_fp8_block_scale_linear` (64 heads), `dsa_indexer_topk_decode` (cluster radix for
  DSpark verification, radix for single-token, native fallback), `flash_mla_sparse_decode(...,
  topk_length=...)`, and `moe_finalize`;
- Side-stream overlap of indexer keys, query/latent path, NVFP4 quant, and shared expert;
- Op-level MoE communication dispatch (`moe_dispatch` / `moe_combine`) over load-fixed workspaces:
  one-shot `lamport_moe_{dispatch,combine}` (<=512 rows/rank), MNNVL `a2a_moe_{dispatch,combine}`
  (>512 rows/rank, world==4), or NCCL `allgather_list` / per-tensor `allgather` + `reducescatter`
  (>512 rows/rank, world==8).
"""

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional, Tuple, cast

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm import deep_gemm as _deep_gemm
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.attention.backends.sparse import offload as _sparse_offload_mod
from tensorrt_llm._torch.attention.backends.sparse import (
    offload_kernels as _sparse_offload_kernels_mod,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import step_contract_enabled
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (
    flashinfer_silu_and_mul,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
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
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_fp8_mqa_logits import (  # noqa: E501
    build as build_ix_logits,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_fp8_mqa_logits import (  # noqa: E501
    cute_dsl_fp8_mqa_logits,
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
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_decode import (  # noqa: E501
    flash_mla_sparse_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.indexer_k_cache_gather_op import (  # noqa: E501
    indexer_k_cache_gather_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_indexer_q_side_fused import (  # noqa: E501
    ssmax_indexer_q_side_fused,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_scaling_fused_q import (  # noqa: E501
    ssmax_scaling_fused_q,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark.draft_ops import (
    triton_draft_attention,
    triton_embed_draft_block,
    triton_latent_tail,
    triton_markov_gate,
    triton_markov_input,
    triton_markov_logits,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.cute_dsl_fp8_block_scale_linear import (  # noqa: E501
    cute_dsl_fp8_block_scale_linear,
    prepare_weight_scale,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.renorm_moe_routing_op import (
    renorm_moe_routing_op,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor.guided_decoder import CapturableGuidedDecoder
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.flash_mla import get_mla_metadata
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import CudaStream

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
from ..ops.activation.triton_widen_softcap import triton_widen_softcap
from ..ops.attention.flash_mla_sparse_ctx_dep import flash_mla_sparse_ctx
from ..ops.comm.a2a_moe_combine import a2a_moe_combine
from ..ops.gemm.low_m_cublas_mm import low_m_cublas_mm as cublas_mm
from ..ops.moe.moe_finalize import moe_finalize
from ..runtime_hooks import build_dep_runtime_hooks, build_ml4_copy_plan
from ..vision import VisionTower, _image_rows, _splice_image_rows
from . import weights as _weights
from .ops.activation.silu_and_mul_fp8_quantize import silu_and_mul_fp8_quantize
from .ops.cache.sparse_meta_fused import (
    fused_remap_verify_slots_group,
    fused_select_sparse_history_units,
)
from .ops.comm._moe_workspace import use_one_shot
from .ops.comm.moe_combine import moe_combine, moe_combine_epilogue
from .ops.comm.moe_dispatch import build_moe_comm_handle, moe_combine_payload, moe_dispatch
from .ops.gemm.layer_norm_fp8_block_scale_linear import layer_norm_fp8_block_scale_linear
from .ops.gemm.mla_v_up_fp8_block_scale_linear import (
    SF_TILE_ROWS,
    mla_v_up_fp8_block_scale_linear,
    v_up_fp8_quantize_into,
)
from .ops.norm.fused_add_rmsnorm_quantize import (
    fused_add_rmsnorm_bf16_fp8_quantize,
    fused_add_rmsnorm_fp8_fp4_quantize,
    fused_add_rmsnorm_fp8_quantize,
)

# Optional sparse-offload runtime symbols resolved via capability probing so dense DEP runs
# standalone when sparse offload runtime helpers are absent.
_build_offload_layer_plan = getattr(_sparse_offload_mod, "build_offload_layer_plan", None)
_can_use_native_merge_verify = getattr(
    _sparse_offload_kernels_mod, "_can_use_native_merge_verify", None
)
gather_sparse_write_slots = getattr(_sparse_offload_kernels_mod, "gather_sparse_write_slots", None)
merge_verify_selections = getattr(_sparse_offload_kernels_mod, "merge_verify_selections", None)
offset_sparse_slots_inplace = getattr(
    _sparse_offload_kernels_mod, "offset_sparse_slots_inplace", None
)
remap_verify_slots = getattr(_sparse_offload_kernels_mod, "remap_verify_slots", None)

# capacity: fixed: 256 MiB fp32 prefill logits tile (64 rows at 1M keys).
_PREFILL_LOGITS_CEILING = 1 << 26
# Above 128K keys, cap each prefill query tile to one SM wave for tier-0 GVR top-k.
_TOPK_WAVE_TILE_KEYS = 1 << 17
# DSpark verification (next_n=4) rows and columns served by ragged GVR / cluster_radix_topk_decode.
_TOPK_VERIFY_COLUMNS = (20480, 1048584)
_TOPK_VERIFY_ROWS = tuple(range(4, 257, 4))
# Max gathered tokens per MoE runner call (per world size, eager vs chunked prefill).
_EXPERT_CALL_TOKENS = {4: 131072, 8: 32768}
_EXPERT_CALL_TOKENS_CHUNKED = {4: 32768, 8: 32768}
_EXPERT_TUNE_CAP = 32768
# One-shot Lamport MoE workspace row ceiling per rank (72 MiB at dep4, 144 MiB at dep8).
_ONE_SHOT_ROWS = 512
# World size that uses MNNVL alltoall above _ONE_SHOT_ROWS (8-rank multi-node keeps NCCL).
_A2A_WORLD = 4
# Max per-rank token count for skip_empty Triton moe_finalize on A2A PrefillTarget._moe steps.
_PREFILL_SKIP_EMPTY_MAX_ROWS = 8192
# SM107 212-SM Green Context SM partition for A2A combine and shared MLP overlap.
_PREFILL_GREEN_SHARED_SMS = 176
_PREFILL_GREEN_MIN_COMM_SMS = 16
_PREFILL_GREEN_COSCHEDULED_SMS = 8
# Minimum decode rows to enable grouped FlashMLA s_q=q_len verification.
_FLASHMLA_GROUPED_MIN_ROWS = 96
# Reserved-minus-allocated byte threshold for releasing transient eager-warmup slabs.
_DECODE_WARMUP_FLUSH_THRESHOLD_BYTES = 512 << 20
# Upper context workspace ceiling (1.125 GiB): holds one 1M-context request whole.
_CTX_WORKSPACE_MAX_ROWS = 1 << 20


def _prefill_logits_budget(max_num_tokens: int, max_seq_len: int) -> int:
    return _shared_prefill_logits_budget(max_num_tokens, max_seq_len, _PREFILL_LOGITS_CEILING)


def _dep_ctx_workspace_rows(md) -> int:
    """Context workspace rows: up to max_seq_len clamped to [2**19, 2**20]."""
    ceiling = min(max(md.max_seq_len, _CTX_WORKSPACE_ROWS), _CTX_WORKSPACE_MAX_ROWS)
    return min(_most_ctx_kv(md), ceiling)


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


def _routed_experts(
    core: "MistralLarge4DepModelingV2",
    m,
    gathered,
    out=None,
    use_triton_finalize: bool = False,
    *,
    skip_zero_rows: bool = False,
    skip_empty: bool = False,
) -> torch.Tensor:
    """Run this rank's NVFP4 expert window over dispatched rows in bounded chunks."""
    codes, scales, ids, weights = gathered
    total = codes.shape[0]
    sf_row = scales.numel() // total
    call = core.expert_call_tokens
    routed_all = out
    if out is None and (total > call or use_triton_finalize):
        routed_all = codes.new_empty((total, core.hidden), dtype=torch.bfloat16)
    for lo in range(0, total, call):
        hi = min(lo + call, total)
        part = fp4_block_scale_moe_runner(
            None, None, codes[lo:hi], scales[lo * sf_row : hi * sf_row].view(torch.float8_e4m3fn),
            m.fc1_w, m.fc1_s, None, None, None, None, m.fc2_w, m.fc2_s, None, m.out1, m.out1_gate,
            m.out2, core.num_experts, core.topk, None, None, core.moe_inter, core.expert_offset,
            core.local_experts, None, _MOE_ROUTING_METHOD, not use_triton_finalize, _MOE_ACT_SWIGLU,
            topk_weights=weights[lo:hi], topk_ids=ids[lo:hi],
            tune_max_num_tokens=core.expert_tune_tokens,
            output=None if out is None or use_triton_finalize else out[lo:hi],
        )  # fmt: skip
        if use_triton_finalize:
            permuted, _, idx = part
            moe_finalize(
                permuted,
                idx,
                weights[lo:hi],
                routed_all[lo:hi],
                skip_zero_rows=skip_zero_rows,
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


def _layer_views(core: "MistralLarge4DepModelingV2") -> list[SimpleNamespace]:
    """Every layer's operands, with FP8 scales converted once to Rubin R128c4 K32."""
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
                wq_b_s=prepare_weight_scale(w[p + "ix_wq_b_s"].t(), w[p + "ix_wq_b"].shape[1]),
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
                wq_s=prepare_weight_scale(w[p + "wq_s"].t(), w[p + "wq"].shape[1]),
                ssmax_s=w[p + "ssmax_s"],
                ssmax_b=w[p + "ssmax_b"],
                wkv_a=w[p + "wkv_a"].t() if owner else None,
                kv_norm=w[p + "kv_a_norm"] if owner else None,
                k_b=kvb[:hn].reshape(heads, nope, kv_lora),
                v_b_t=torch.transpose(kvb[hn:].reshape(heads, v_dim, kv_lora), 1, 2),
                wo=w[p + "wo"],
                wo_s=prepare_weight_scale(w[p + "wo_s"].t(), w[p + "wo"].shape[1]),
                ffn_norm=w[p + "ffn_norm"],
                mlp_gu=w[p + "mlp_gu"],
                mlp_gu_s=prepare_weight_scale(w[p + "mlp_gu_s"].t(), w[p + "mlp_gu"].shape[1]),
                mlp_dn=w[p + "mlp_dn"],
                mlp_dn_s=prepare_weight_scale(w[p + "mlp_dn_s"].t(), w[p + "mlp_dn"].shape[1]),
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

        self.w = _weights.MODEL_WEIGHTS.declare(_weights.MODEL_WEIGHTS.dims(self))

        self._rope: SimpleNamespace | None = None
        self._derived_for = None
        self._ix_k = None
        self._ix_k_checked = False
        self._pool_row: list[int] = []
        self._offloaded_layers: frozenset[int] = frozenset()
        self._offload_plan: dict[int, SimpleNamespace] = {}
        self._offload_max_group_size: int = 1
        self._offload_group_offsets: dict[int, tuple[int, ...]] = {}
        self._stride_factor = 0
        self._max_ctx_len = 0
        self.prefill_logits_budget = 0
        self.topk_wave_rows = 0
        self.ctx_workspace_rows = 0
        self.expert_call_tokens = 0
        self.expert_tune_tokens = 0
        self._ix_topk_selector = None
        self._gvr_ws: torch.Tensor | None = None
        self._ix_logits = None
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
        one_shot_rows = _ONE_SHOT_ROWS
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
            _A2A_WORLD,
            self.dp_pg,
        )
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)

    def build_kernels(self, dev: int) -> None:
        """Build rank-local RoPE tables and prefill MQA scorer ahead of capture."""
        self._rope = _rope_tables(
            self.model_config.pretrained_config,
            self.w["lerope_alpha"],
            self.rope_rows,
            self.w["final_norm"].dtype,
            self.w["final_norm"].device,
            identity_rows=1,
        )
        self._ix_logits = build_ix_logits(dev)
        self._ix_k = {
            contiguous: build_ix_k_cache(dev, is_neox=False, cache_contiguous=contiguous)
            for contiguous in (False, True)
        }

    def _derive_first_step(self, md) -> None:
        """Derive engine-owned KV pool geometry and max_seq_len-dependent selectors once."""
        if md.kv_cache_manager is self._derived_for:
            return
        dev = torch.cuda.current_device()
        mgr = md.kv_cache_manager
        if getattr(mgr, "latent_layout", None) != _LATENT_LAYOUT:
            raise RuntimeError(
                f"this target attends over an {_LATENT_LAYOUT} latent pool with owner-only "
                f"pages (MistralLarge4CacheManager); the engine built {type(mgr).__name__} "
                f"with layout {getattr(mgr, 'latent_layout', None)!r}. Use KV cache manager V2 "
                "and kv_cache_config.dtype auto, fp8 or fp8_ds_mla."
            )
        if list(mgr.kv_source_layers) != self.kv_source:
            raise RuntimeError("the KV cache manager's kv_source_layers differ from the config's")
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
        # Partition layers into GPU-resident owners (indexed through latent_pool) and
        # host-offloaded sparse owners (indexed through per-layer GPU arenas).
        offloaded = frozenset(
            i
            for i in range(self.num_layers)
            if getattr(mgr, "is_layer_sparse_offloaded", lambda _: False)(i)
        )
        self._offloaded_layers = offloaded
        self._pool_row = [
            -1 if i in offloaded else mgr.latent_pool_row(i) for i in range(self.num_layers)
        ]
        gpu_owners = getattr(mgr, "gpu_owner_layers", mgr.kv_owner_layers)
        self._stride_factor = len(gpu_owners) * md.tokens_per_block
        self._arena_kv = {i: mgr.get_sparse_arena_kv(i) for i in offloaded}
        self._sparse_fetch_stream = torch.cuda.Stream(device=dev) if offloaded else None
        if offloaded:
            missing_sparse = [
                name
                for name, fn in (
                    ("offload.build_offload_layer_plan", _build_offload_layer_plan),
                    ("offload_kernels._can_use_native_merge_verify", _can_use_native_merge_verify),
                    ("offload_kernels.gather_sparse_write_slots", gather_sparse_write_slots),
                    ("offload_kernels.merge_verify_selections", merge_verify_selections),
                    ("offload_kernels.offset_sparse_slots_inplace", offset_sparse_slots_inplace),
                    ("offload_kernels.remap_verify_slots", remap_verify_slots),
                )
                if fn is None
            ]
            if missing_sparse:
                raise RuntimeError(
                    "Sparse KV offload layers are configured, but required sparse offload runtime "
                    f"helpers are unavailable in this build: {', '.join(missing_sparse)}"
                )
            descriptors = mgr.get_sparse_offload_descriptors()
            self._offload_plan, self._offload_max_group_size = _build_offload_layer_plan(
                descriptors
            )
            self._offload_group_offsets = {
                layer_idx: (
                    0,
                    *(self._offload_plan[f].offset_from_owner for f in plan.prefetch_followers),
                )
                for layer_idx, plan in self._offload_plan.items()
                if plan.is_group_owner
            }
            # Warm native merge_verify_selections opt-in SMEM limit once outside CUDA graph capture.
            dummy_1d = torch.empty(1, dtype=torch.int32, device=dev)
            verify_tokens = getattr(mgr, "_ml4_verify_tokens", 1)
            _can_use_native_merge_verify(verify_tokens * self.idx_topk, dummy_1d, dummy_1d)
            if self._decode is not None:
                self._decode._ensure_fetch_join_events(self._offload_max_group_size)
        else:
            self._offload_plan = {}
            self._offload_max_group_size = 1
            self._offload_group_offsets = {}
        # The decode scorer's column count: frozen into a capture, so an engine constant.
        self._max_ctx_len = md.max_seq_len
        self.prefill_logits_budget = _prefill_logits_budget(md.max_num_tokens, md.max_seq_len)
        sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
        self.topk_wave_rows = sm_count
        self.ctx_workspace_rows = _dep_ctx_workspace_rows(md)
        calls = (
            _EXPERT_CALL_TOKENS_CHUNKED
            if md.runtime_features.chunked_prefill
            else _EXPERT_CALL_TOKENS
        )
        self.expert_call_tokens = calls[len(self.dp_group)]
        self.expert_tune_tokens = min(
            self.expert_call_tokens, len(self.dp_group) * md.max_num_tokens, _EXPERT_TUNE_CAP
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
        if self._ix_logits is None:
            self._ix_logits = build_ix_logits(dev)
        if self._ix_k is None:
            self._ix_k = {
                contiguous: build_ix_k_cache(dev, is_neox=False, cache_contiguous=contiguous)
                for contiguous in (False, True)
            }
        self._derived_for = md.kv_cache_manager

    def _select_target(self, attn_metadata) -> "PrefillTarget | DecodeTarget":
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
    return triton_widen_softcap(shell.lm_head(hidden), shell.softcap, use_pdl=shell._use_pdl)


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
    residual = noise_embedding.reshape(rows, hidden).clone()
    x = flashinfer_rmsnorm(residual, draft._layers[0].attn_norm, core.eps)
    if not noise_embedding.is_cuda:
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
    for i, layer in enumerate(draft._layers):
        q = cublas_mm(x, layer.q, None, None).view(batch, block, core.heads, core.qk_dim)
        bmm_out(
            q[..., : core.nope].reshape(rows, core.heads, core.nope).transpose(0, 1),
            layer.k_b,
            query[..., : core.kv_lora].view(rows, core.heads, core.kv_lora).transpose(0, 1),
        )
        kv = cublas_mm(x, layer.kv_a, None, None)
        block_kv = triton_latent_tail(
            kv,
            layer.kv_norm.view(1, core.kv_lora),
            core.eps,
            query_positions.reshape(rows),
            draft._rope.indexer,
            kv.new_empty((batch, block, core.lat_dim)),
            q=q.view(rows, core.heads * core.qk_dim),
            query=query,
            nope=core.nope,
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
        o, residual = flashinfer_fused_add_rmsnorm(partial, residual, layer.ffn_norm, core.eps)
        activated = flashinfer_silu_and_mul(cublas_mm(o, layer.w13, None, None))
        mlp = cublas_mm(activated, layer.down, None, None)
        x, residual = flashinfer_fused_add_rmsnorm(mlp, residual, layer.next_norm, core.eps)
    return x


def _build_green_streams(
    device: int, shared_sms: int
) -> (
    tuple[
        torch.cuda.ExternalStream,
        torch.cuda.ExternalStream,
        int,
        int,
        list[tuple[object, object]],
    ]
    | None
):
    """Split SM107 device SMs into disjoint Green Context streams for shared MLP and A2A combine.

    Uses CUDA 13.4+ ``cuDevSmResourceSplit`` (with 8-SM coscheduled granularity matching SM107's
    green-context split alignment, falling back to ``cuDevSmResourceSplitByCount``) and
    ``cuGreenCtxCreate`` / ``cuGreenCtxStreamCreate``. Returns ``None`` whenever the driver split
    is unavailable or leaves fewer than ``_PREFILL_GREEN_MIN_COMM_SMS`` comm SMs, so callers fall
    back cleanly to an ordinary priority/side stream.
    """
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
        if hasattr(drv, "cuDevSmResourceSplit") and hasattr(drv, "CU_DEV_SM_RESOURCE_GROUP_PARAMS"):
            params = drv.CU_DEV_SM_RESOURCE_GROUP_PARAMS()
            params.smCount = int(shared_sms)
            for attr in ("coscheduledSmCount", "coscheduledSMCount"):
                if hasattr(params, attr):
                    setattr(params, attr, _PREFILL_GREEN_COSCHEDULED_SMS)
            res_list, rem = _ck(
                drv.cuDevSmResourceSplit(1, full, 0, [params]),
                "cuDevSmResourceSplit",
            )
            r_shared, r_comm = res_list[0], rem
        else:
            res_list, _groups, rem = _ck(
                drv.cuDevSmResourceSplitByCount(1, full, 0, int(shared_sms)),
                "cuDevSmResourceSplitByCount",
            )
            r_shared, r_comm = res_list[0], rem
        actual_shared = int(r_shared.sm.smCount)
        actual_comm = int(r_comm.sm.smCount)
        if actual_shared < 2 or actual_comm < _PREFILL_GREEN_MIN_COMM_SMS:
            return None
        handles: list[tuple[object, object]] = []
        streams: list[torch.cuda.ExternalStream] = []
        try:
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
        except Exception:
            for gctx, cstream in handles:
                try:
                    drv.cuStreamDestroy(cstream)
                except Exception:
                    pass
                try:
                    drv.cuGreenCtxDestroy(gctx)
                except Exception:
                    pass
            raise
        return streams[0], streams[1], actual_shared, actual_comm, handles
    except (ImportError, RuntimeError, OSError, AttributeError) as exc:
        logger.warning(
            "modeling_v2 Mistral Large 4 SM107 DEP: Green Context SM split unavailable (%s); "
            "falling back to priority stream",
            exc,
        )
        return None


class PrefillTarget:
    """Context-bearing steps (and mixed steps with generation rows behind context rows)."""

    def __init__(self, core: MistralLarge4DepModelingV2) -> None:
        self.core = core
        self._contract_pending = step_contract_enabled()
        self._layers = _layer_views(core)
        self._embed = core.w["embed"]
        self._norm0 = core.w["l0_attn_norm"]
        self._gvr_prefill_warmed = False
        self._moe_fork = torch.cuda.Event()
        self._moe_join = torch.cuda.Event()
        self._shared_join = torch.cuda.Event()
        self._moe_done = torch.cuda.Event()
        self._shared_green_stream: torch.cuda.ExternalStream | None = None
        self._shared_green_sms = 0
        self._comm_green_sms = 0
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
                    self._comm_green_sms,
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
        return cute_dsl_fp8_block_scale_linear(x, w, w_s)

    def _linear_fp8_prequant(self, codes, scale, w, w_s):
        return torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(codes, w, scale, w_s, fine_grained_m=True)

    def _latent(self, x, L, nope_lat):
        core = self.core
        kv = cublas_mm(x, L.wkv_a)
        if L.rope:
            c_kv = kv[:, : core.kv_lora]
            flashinfer_rmsnorm(c_kv, L.kv_norm, core.eps, out=c_kv)
            return kv
        flashinfer_rmsnorm(kv, L.kv_norm, core.eps, out=nope_lat[:, : core.kv_lora])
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
            core.idx_weight_scale, q_fp8, weights,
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
            logits = cute_dsl_fp8_paged_mqa_logits(
                torch.reshape(q_fp8[tc:], [num_gens, next_n, core.idx_heads, core.idx_dim]),
                k_pool,
                weights[tc:],
                kv_lens,
                step["indexer_k_cache_block_offsets"][ctx : ctx + num_gens],
                step["scheduler_metadata_buffer"],
                core._max_ctx_len,
            )
            dsa_indexer_topk_decode(
                logits, kv_lens, topk_buf[tc:], next_n,
                step["radix_aux_indices"], step["radix_aux_logits"],
                selector=core._ix_topk_selector,
            )  # fmt: skip

    def _ix_plan(self, step, tc: int) -> list[SimpleNamespace]:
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
                    tile = max(1, core.prefill_logits_budget // n_k)
                    if n_k >= _TOPK_WAVE_TILE_KEYS:
                        tile = min(tile, core.topk_wave_rows)
                    for lo in range(token_start, token_end, tile):
                        hi = min(lo + tile, token_end)
                        ks = chunk.cu_seqlen_ks[lo - chunk.token_start : hi - chunk.token_start]
                        ke = chunk.cu_seqlen_ke[lo - chunk.token_start : hi - chunk.token_start]
                        if shift:
                            ks, ke = torch.sub(ks, shift), torch.sub(ke, shift)
                        tiles.append((lo, hi, ks, ke))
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
            plan = step["ix_plan"] = self._ix_plan(step, tc)
        if core._gvr_ws is None:
            core._gvr_ws = gvr_workspace(q_fp8.device)
        if not self._gvr_prefill_warmed:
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
            for lo, hi, ks, ke in block.tiles:
                logits = cute_dsl_fp8_mqa_logits(
                    q_fp8[lo:hi], (ck, cs), weights[lo:hi], ks, ke, compiled=core._ix_logits
                )
                cute_dsl_gvr_topk_prefill(
                    logits, ks, ke, topk_buf[lo:hi], core.idx_topk, core._gvr_ws
                )
                del logits

    def _attn_ctx(self, step, L, fused_q, attn_out, req_idx, topk_buf, ctx, ws_rows):
        core = self.core
        selects = L.indexer is not None and not step["skip_ctx"]
        for g in ctx.groups:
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
            )
            self._v_up(L, lat, attn_out[q0:q1])

    def _v_up(self, L, lat, out):
        core = self.core
        bmm_out(
            torch.transpose(lat, 0, 1),
            L.v_b_t,
            torch.transpose(torch.reshape(out, [out.shape[0], core.heads, core.v_dim]), 0, 1),
        )

    def _v_up_quantize_into(self, L, lat, codes, scale_u8, row_offset: int, scale_end: int):
        v_up_fp8_quantize_into(
            lat, L.v_b_t, codes, scale_u8, row_offset, scale_end, use_pdl=self.core._use_pdl
        )

    def _attn_ctx_quant(
        self, step, L, fused_q, codes, scale_u8, req_idx, topk_buf, ctx, ws_rows, has_gen: bool
    ):
        core = self.core
        selects = L.indexer is not None and not step["skip_ctx"]
        last_group = len(ctx.groups) - 1
        padded = scale_u8.numel() * 32 // (core.heads * core.v_dim)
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
            )
            scale_end = padded if (idx == last_group and not has_gen) else q1
            self._v_up_quantize_into(L, lat, codes, scale_u8, q0, scale_end)
            del lat

    def _dense_prequant(self, o_fp8, o_fp8_s, L):
        gu = self._linear_fp8_prequant(o_fp8, o_fp8_s, L.mlp_gu, L.mlp_gu_s)
        codes, scale = silu_and_mul_fp8_quantize(gu, use_pdl=self.core._use_pdl)
        del gu
        return self._linear_fp8_prequant(codes, scale, L.mlp_dn, L.mlp_dn_s)

    def _dense(self, o, L):
        gu = self._linear_fp8(o, L.mlp_gu, L.mlp_gu_s)
        codes, scale = silu_and_mul_fp8_quantize(gu, use_pdl=self.core._use_pdl)
        del gu
        return self._linear_fp8_prequant(codes, scale, L.mlp_dn, L.mlp_dn_s)

    def _moe(
        self,
        o,
        L,
        counts: tuple[int, ...],
        *,
        prequant_pack: list[torch.Tensor] | None = None,
        residual: torch.Tensor | None = None,
        emit_fp8: bool = False,
    ):
        core = self.core
        m = L.moe
        comm = core.moe_comm
        has_prequant = prequant_pack is not None
        if has_prequant:
            o_bf16, o_fp8, o_fp8_s, codes, scales = prequant_pack
            prequant_pack.clear()
        else:
            o_bf16, o_fp8, o_fp8_s, codes, scales = o, None, None, None, None
        # Uniform collective decision across all ranks (depends only on shared `counts` and
        # load-time `comm.a2a`, never on rank-local row count alone).
        is_a2a = (not use_one_shot(counts, comm)) and (comm.a2a is not None)
        if is_a2a:
            a2a = comm.a2a
            if has_prequant:
                ids, weights = _own_routing(core, m, o_bf16)
                del o_bf16
                gathered = moe_dispatch(codes, scales, ids, weights, counts, comm)
                del codes, scales, ids, weights
            else:
                own = _own_expert_inputs(core, m, o_bf16)
                gathered = moe_dispatch(*own, counts, comm)
                del own
            skip_empty = max(counts) <= _PREFILL_SKIP_EMPTY_MAX_ROWS
            routed_all = _routed_experts(
                core,
                m,
                gathered,
                moe_combine_payload(counts, comm),
                use_triton_finalize=skip_empty,
                skip_empty=skip_empty,
            )
            del gathered
            comm_stream = getattr(self, "_comm_stream", None)
            if comm_stream is not None:
                main = torch.cuda.current_stream()
                shared_stream = getattr(self, "_shared_green_stream", None)
                can_set_dg_sms = hasattr(_deep_gemm, "get_num_sms") and hasattr(
                    _deep_gemm, "set_num_sms"
                )
                self._moe_fork.record(main)
                comm_stream.wait_event(self._moe_fork)
                if shared_stream is not None:
                    shared_stream.wait_event(self._moe_fork)
                    with torch.cuda.stream(comm_stream):
                        routed = a2a_moe_combine(routed_all, a2a)
                        self._moe_join.record(comm_stream)
                    orig_sms = _deep_gemm.get_num_sms() if can_set_dg_sms else None
                    if can_set_dg_sms and self._shared_green_sms > 0:
                        _deep_gemm.set_num_sms(self._shared_green_sms)
                    try:
                        with torch.cuda.stream(shared_stream):
                            shared = (
                                self._dense_prequant(o_fp8, o_fp8_s, L)
                                if has_prequant
                                else self._dense(o_bf16, L)
                            )
                            self._shared_join.record(shared_stream)
                    finally:
                        if can_set_dg_sms and orig_sms is not None:
                            _deep_gemm.set_num_sms(orig_sms)
                    main.wait_event(self._moe_join)
                    main.wait_event(self._shared_join)
                    if residual is not None:
                        res = moe_combine_epilogue(
                            routed,
                            shared,
                            residual,
                            L.next_norm,
                            core.eps,
                            emit_fp8=emit_fp8,
                            use_pdl=core._use_pdl,
                        )
                    else:
                        res = torch.add(routed, shared)
                    # Keep cross-stream producer outputs alive until main finishes reading them.
                    self._moe_done.record(main)
                    comm_stream.wait_event(self._moe_done)
                    shared_stream.wait_event(self._moe_done)
                    del routed_all, routed, shared, o_fp8, o_fp8_s
                    return res
                with torch.cuda.stream(comm_stream):
                    routed = a2a_moe_combine(routed_all, a2a)
                    self._moe_join.record(comm_stream)
                shared = (
                    self._dense_prequant(o_fp8, o_fp8_s, L)
                    if has_prequant
                    else self._dense(o_bf16, L)
                )
                del o_fp8, o_fp8_s
                main.wait_event(self._moe_join)
                if residual is not None:
                    res = moe_combine_epilogue(
                        routed,
                        shared,
                        residual,
                        L.next_norm,
                        core.eps,
                        emit_fp8=emit_fp8,
                        use_pdl=core._use_pdl,
                    )
                else:
                    res = torch.add(routed, shared)
                # Reverse wait keeps comm_stream's `routed` storage live past main's consumer.
                self._moe_done.record(main)
                comm_stream.wait_event(self._moe_done)
                del routed_all, routed, shared
                return res
            routed = a2a_moe_combine(routed_all, a2a)
            shared = (
                self._dense_prequant(o_fp8, o_fp8_s, L) if has_prequant else self._dense(o_bf16, L)
            )
            del routed_all, o_fp8, o_fp8_s
            if residual is not None:
                return moe_combine_epilogue(
                    routed,
                    shared,
                    residual,
                    L.next_norm,
                    core.eps,
                    emit_fp8=emit_fp8,
                    use_pdl=core._use_pdl,
                )
            routed.add_(shared)
            return routed

        # Non-A2A prefill path runs on a single stream to bound peak activation memory.
        shared = self._dense_prequant(o_fp8, o_fp8_s, L) if has_prequant else self._dense(o_bf16, L)
        del o_fp8, o_fp8_s
        if has_prequant:
            ids, weights = _own_routing(core, m, o_bf16)
            del o_bf16
            gathered = moe_dispatch(codes, scales, ids, weights, counts, comm)
            del codes, scales, ids, weights
        else:
            own = _own_expert_inputs(core, m, o_bf16)
            gathered = moe_dispatch(*own, counts, comm)
            del own
        routed_all = _routed_experts(core, m, gathered, moe_combine_payload(counts, comm))
        del gathered
        if residual is not None:
            if use_one_shot(counts, comm):
                x_out = moe_combine(
                    routed_all, shared, residual, L.next_norm, core.eps, counts, comm
                )
                return (x_out, None, None) if emit_fp8 else x_out
            mlp = moe_combine(routed_all, shared, None, None, core.eps, counts, comm)
            if emit_fp8:
                o_bf16_out, fp8_c, fp8_s, _ = fused_add_rmsnorm_bf16_fp8_quantize(
                    mlp, residual, L.next_norm, core.eps, use_pdl=core._use_pdl
                )
                return o_bf16_out, fp8_c, fp8_s
            x_out, _ = flashinfer_fused_add_rmsnorm(mlp, residual, L.next_norm, core.eps)
            return x_out
        return moe_combine(routed_all, shared, None, None, core.eps, counts, comm)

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

    def _ctx_workspace(self, step, tc: int, dev) -> SimpleNamespace:
        room = self.core.ctx_workspace_rows
        n = step["num_contexts"]
        kv, new = step["host_cu_ctx_kv"], step["host_cu_ctx_new"]
        assert new[n] == tc, (new[n], tc)
        cu = step["cu_ctx_kv"]
        groups, sizes = [], set()
        r0 = 0
        while r0 < n:
            r1 = r0 + 1
            if kv[r1] - kv[r0] > room:
                while r1 < n and kv[r1 + 1] - kv[r1] > room:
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
            while r1 < n and kv[r1 + 1] - kv[r0] <= room:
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
                )
            )
            r0 = r1
        return SimpleNamespace(groups=groups, sched={rows: get_mla_metadata()[0] for rows in sizes})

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
        *,
        x_fp8_ref: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_wo_out: bool = False,
    ):
        core = self.core
        rows = x.shape[0]
        if L.indexer is not None:
            self._indexer(step, x, pos, L, topk_buf, tc, skip_ctx, skip_gen)
        q_size = rows * _FLASH_MLA_HEADS * core.lat_dim
        # The context workspace has ctx_workspace_rows rows on every context step so the
        # KV-capacity profiling forward allocates it and the KV pool leaves it free.
        ws_size = core.ctx_workspace_rows * core.lat_dim if tc else 0
        buf = torch.empty([q_size + ws_size], dtype=torch.bfloat16, device=x.device)
        fq = buf[:q_size].view(rows, _FLASH_MLA_HEADS, core.lat_dim)
        if x_fp8_ref:
            x_fp8_c, x_fp8_s = x_fp8_ref.pop()
            q = self._linear_fp8_prequant(x_fp8_c, x_fp8_s, L.wq, L.wq_s)
            del x_fp8_c, x_fp8_s
        else:
            q = self._linear_fp8(x, L.wq, L.wq_s)
        q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
        ssmax_scaling_fused_q(q3, pos, L.ssmax_s, L.ssmax_b, q3, fq[..., core.kv_lora :], L.rope)
        bmm_out(
            torch.transpose(q3[..., : L.nope], 0, 1), L.k_b,
            torch.transpose(fq[..., : core.kv_lora], 0, 1),
        )  # fmt: skip
        del q, q3
        if L.owner:
            ds_mla_rope_append(
                self._latent(x, L, s.nope_lat), fq, pos, core._rope.indexer, req_idx,
                step["block_table"], step["latent_pool"], core._pool_row[L.index], L.rope,
            )  # fmt: skip
        if return_wo_out:
            padded = (rows + SF_TILE_ROWS - 1) // SF_TILE_ROWS * SF_TILE_ROWS
            codes = torch.empty(
                (rows, core.heads * core.v_dim), dtype=torch.float8_e4m3fn, device=x.device
            )
            scale_u8 = torch.empty(
                (padded * core.heads * core.v_dim // 32,), dtype=torch.uint8, device=x.device
            )
            has_gen = rows > tc
            if tc:
                ws_rows = buf[q_size:].view(core.ctx_workspace_rows, core.lat_dim)
                self._attn_ctx_quant(
                    step, L, fq[:tc], codes, scale_u8, req_idx, topk_buf, ctx, ws_rows, has_gen
                )
            if has_gen:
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
                self._v_up_quantize_into(L, lat, codes, scale_u8, tc, padded)
                del lat
            del buf, fq
            wo_out = self._linear_fp8_prequant(codes, scale_u8, L.wo, L.wo_s)
            del codes, scale_u8
            return wo_out
        attn_out = buf[: rows * core.heads * core.v_dim].view(rows, core.heads * core.v_dim)
        if tc:
            ws_rows = buf[q_size:].view(core.ctx_workspace_rows, core.lat_dim)
            self._attn_ctx(step, L, fq[:tc], attn_out[:tc], req_idx, topk_buf, ctx, ws_rows)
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
            self._v_up(L, lat, attn_out[tc:])
        return attn_out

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
        ctx = self._ctx_workspace(step, tc, dev) if tc else None

        x = flashinfer_rmsnorm(h, self._norm0, core.eps)
        x_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        residual = h if inputs_embeds is None else h.clone()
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
                return_wo_out=True,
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
                        dense_out, residual, L.next_norm, core.eps
                    )
                del dense_out
            else:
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
                res = self._moe(
                    None,
                    L,
                    counts,
                    prequant_pack=o_pack,
                    residual=residual,
                    emit_fp8=emit_next_fp8,
                )
                del o_pack
                if emit_next_fp8:
                    x, x_fp8_c, x_fp8_s = res
                    x_fp8 = (x_fp8_c, x_fp8_s) if x_fp8_c is not None else None
                    del x_fp8_c, x_fp8_s
                else:
                    x = res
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

    def __init__(self, core: MistralLarge4DepModelingV2) -> None:
        self.core = core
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
        self._write_fork = torch.cuda.Event()
        self._write_ready = torch.cuda.Event()
        self._fetch_fork = torch.cuda.Event()
        self._fetch_join = torch.cuda.Event()
        self._fetch_join_events = [torch.cuda.Event() for _ in range(4)]

    def _ensure_fetch_join_events(self, count: int) -> None:
        while len(self._fetch_join_events) < count:
            self._fetch_join_events.append(torch.cuda.Event())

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
        return step

    def _latent(self, x, L, nope_lat):
        core = self.core
        kv = cublas_mm(x, L.wkv_a)
        if L.rope:
            c_kv = kv[:, : core.kv_lora]
            flashinfer_rmsnorm(c_kv, L.kv_norm, core.eps, out=c_kv)
            return kv
        flashinfer_rmsnorm(kv, L.kv_norm, core.eps, out=nope_lat[:, : core.kv_lora])
        return nope_lat

    def _indexer_keys(self, step, x, pos, L):
        core = self.core
        ix = L.indexer
        table = core._rope.indexer if ix.rope else core._rope.identity
        kw = cublas_mm(x, ix.wk_wp)
        k_pool = step["ix_pools"][L.index]
        cute_dsl_indexer_k_cache_update(
            kw[:, : core.idx_dim], ix.k_norm_w, ix.k_norm_b, pos,
            table.view(-1, 2, core.rope_dim // 2), k_pool,
            step["slot_mapping_fp8"], step["slot_mapping_scale"], x.shape[0],
            is_neox=False, compiled=core._ix_k[k_pool.is_contiguous()], validate=False,
        )  # fmt: skip
        return kw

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
        q_fp8, weights = ssmax_indexer_q_side_fused(
            q, pos, ix.ssmax_s, ix.ssmax_b, table, kw[:, core.idx_dim :],
            core.idx_weight_scale, q_fp8, weights,
        )  # fmt: skip
        num_gens = step["num_seqs"]
        next_n = rows // num_gens
        kv_lens = step["kv_lens_cuda"][:num_gens]
        logits = cute_dsl_fp8_paged_mqa_logits(
            torch.reshape(q_fp8, [num_gens, next_n, core.idx_heads, core.idx_dim]),
            step["ix_pools"][L.index],
            weights,
            kv_lens,
            step["indexer_k_cache_block_offsets"][:num_gens],
            step["scheduler_metadata_buffer"],
            core._max_ctx_len,
        )
        dsa_indexer_topk_decode(
            logits, kv_lens, topk_buf, next_n,
            step["radix_aux_indices"], step["radix_aux_logits"],
            selector=core._ix_topk_selector,
        )  # fmt: skip
        # Release the 1.00 GiB (B=64, next_n=4, 1M ctx) fp32 logits slab immediately so eager
        # warmup steps do not keep it alive past the indexer return.
        del logits

    def _dense(self, o, L):
        gu = cute_dsl_fp8_block_scale_linear(o, L.mlp_gu, L.mlp_gu_s)
        codes, scale = silu_and_mul_fp8_quantize(gu, use_pdl=self.core._use_pdl)
        del gu
        return torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
            codes, L.mlp_dn, scale, L.mlp_dn_s, fine_grained_m=True
        )

    def _moe(self, o, L, residual, counts: tuple[int, ...]):
        core = self.core
        m = L.moe
        side = core._side_stream
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            codes, scales = _own_codes(m, o)
            self._codes_ready.record()
        ids, weights = _own_routing(core, m, o)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            shared = self._dense(o, L)
        self._codes_ready.wait()
        gathered = moe_dispatch(codes, scales, ids, weights, counts, core.moe_comm)
        use_sparse_combine = use_one_shot(counts, core.moe_comm)
        # Sparse CuTe dispatch masks non-hit remote rows' ids to -1 on non-owning ranks, while
        # sparse combine polls remote peers by reading `sparse_ids` on this rank's own rows
        # (`r_own = own + j`). Preserve `ids` (all 4 original expert IDs for this rank's own rows)
        # when constructing `sparse_ids` so own rows with non-local experts still poll every remote
        # owning peer!
        if use_sparse_combine:
            own_off = sum(counts[: core.dp_rank])
            own_n = counts[core.dp_rank]
            combine_sparse_ids = gathered[2]
            if own_n > 0:
                combine_sparse_ids = combine_sparse_ids.clone()
                combine_sparse_ids[own_off : own_off + own_n].copy_(ids)
        else:
            combine_sparse_ids = None
        routed_all = _routed_experts(
            core,
            m,
            gathered,
            moe_combine_payload(counts, core.moe_comm),
            use_triton_finalize=True,
            skip_zero_rows=use_sparse_combine,
        )
        main.wait_stream(side)
        x = moe_combine(
            routed_all,
            shared,
            residual,
            L.next_norm,
            core.eps,
            counts,
            core.moe_comm,
            sparse_ids=combine_sparse_ids,
            local_experts=core.local_experts if use_sparse_combine else 0,
        )
        return x, residual

    def _attention(self, step, L, x, pos, req_idx, topk_buf, s, skip_gen: bool, capturing: bool):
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

        if L.index in core._offloaded_layers:
            mgr = step["kv_cache_manager"]
            offload_state = step["sparse_offload_state"]
            if offload_state is None:
                raise RuntimeError(
                    f"Layer {L.index} is host-offloaded, but attention metadata has no sparse_offload_state"
                )
            oscr = s.offload
            num_seqs, q_len = oscr.num_seqs, oscr.q_len
            arena_kv = core._arena_kv[L.index]
            plan = core._offload_plan[L.index]

            # Fast path for shared-indexer follower layers: write reservation, union merge,
            # sparse resolve, and host->GPU miss copies were already issued by the group owner.
            if not plan.is_group_owner and plan.can_shift_indices and L.indexer is None:
                q = cute_dsl_fp8_block_scale_linear(x, L.wq, L.wq_s)
                q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
                ssmax_scaling_fused_q(
                    q3, pos, L.ssmax_s, L.ssmax_b, q3, fq[..., core.kv_lora :], L.rope
                )
                bmm_out(
                    torch.transpose(q3[..., : L.nope], 0, 1), L.k_b,
                    torch.transpose(fq[..., : core.kv_lora], 0, 1),
                )  # fmt: skip
                if L.owner:
                    ds_mla_rope_append_arena(
                        self._latent(x, L, s.nope_lat),
                        fq,
                        pos,
                        core._rope.indexer,
                        oscr.write_slots_tok,
                        arena_kv,
                        L.rope,
                        plan.offset_from_owner,
                    )
                if oscr.group_arena_slots is not None:
                    follower_slots = oscr.group_arena_slots[plan.group_member_idx]
                else:
                    offset_sparse_slots_inplace(oscr.arena_slots, plan.offset_from_prev)
                    follower_slots = oscr.arena_slots
                self._fetch_join_events[plan.group_member_idx].wait()
                lat = flash_mla_sparse_decode(
                    s.fused_q, arena_kv, follower_slots, s.offload_sched, core.softmax_scale,
                    None, topk_length=s.topk_len, s_q=s.seq_len_q,
                )  # fmt: skip
                return mla_v_up_fp8_block_scale_linear(
                    lat, L.v_b_t, L.wo, L.wo_s, use_pdl=core._use_pdl
                )

            # Group-owner path (runs once per shared-indexer group).
            topk_3d = topk_buf.view(num_seqs, q_len, core.idx_topk)
            desc = offload_state.layers[L.index]
            fetch_stream = core._sparse_fetch_stream
            overlap_indexer_q = capturing and L.indexer is not None
            async_write = overlap_indexer_q

            # 1. Reserve 1..K+1 in-flight arena cells & gather per-token write slots.
            #    When async_write is active, run on fetch_stream concurrently with _indexer (main)
            #    and q_proj/bmm/latent (side), hiding ~0.53ms of sparsePrepareWriteKernel!
            if async_write:
                self._write_fork.record()
                with torch.cuda.stream(fetch_stream):
                    self._write_fork.wait()
                    write_idx = mgr.prepare_sparse_write_indices(offload_state, L.index)
                    data_slot = offload_state.out_slots[L.index][desc.data_buffer_index]
                    in_flight_data = (
                        write_idx[:, data_slot, :]
                        if write_idx.ndim == 3
                        else write_idx[:, data_slot].unsqueeze(1)
                    )
                    gather_sparse_write_slots(
                        in_flight_data,
                        offload_state.batch_rows[:num_seqs],
                        oscr.write_slots_tok,
                        q_len=q_len,
                        positions=pos,
                        history_lengths=offload_state.history_lengths,
                        unit_tokens=desc.unit_tokens,
                    )
                    self._write_ready.record()
            else:
                write_idx = mgr.prepare_sparse_write_indices(offload_state, L.index)
                data_slot = offload_state.out_slots[L.index][desc.data_buffer_index]
                in_flight_data = (
                    write_idx[:, data_slot, :]
                    if write_idx.ndim == 3
                    else write_idx[:, data_slot].unsqueeze(1)
                )
                gather_sparse_write_slots(
                    in_flight_data,
                    offload_state.batch_rows[:num_seqs],
                    oscr.write_slots_tok,
                    q_len=q_len,
                    positions=pos,
                    history_lengths=offload_state.history_lengths,
                    unit_tokens=desc.unit_tokens,
                )

            def _run_query_and_append(*, wait_write: bool = False) -> None:
                q = cute_dsl_fp8_block_scale_linear(x, L.wq, L.wq_s)
                q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
                ssmax_scaling_fused_q(
                    q3, pos, L.ssmax_s, L.ssmax_b, q3, fq[..., core.kv_lora :], L.rope
                )
                bmm_out(
                    torch.transpose(q3[..., : L.nope], 0, 1), L.k_b,
                    torch.transpose(fq[..., : core.kv_lora], 0, 1),
                )  # fmt: skip
                if L.owner:
                    lat_x = self._latent(x, L, s.nope_lat)
                    if wait_write:
                        self._write_ready.wait()
                    ds_mla_rope_append_arena(
                        lat_x,
                        fq,
                        pos,
                        core._rope.indexer,
                        oscr.write_slots_tok,
                        arena_kv,
                        L.rope,
                        0,
                    )

            if overlap_indexer_q:
                if not async_write:
                    self._write_ready.record()
                with torch.cuda.stream(side):
                    if async_write:
                        self._write_fork.wait()
                    _run_query_and_append(wait_write=True)
                    self._latent_join.record()

            if L.indexer is not None and not skip_gen:
                self._indexer(step, x, pos, L, topk_buf, False, kw=kw, keys_ready=keys_ready)

            # 2. Deduplicate [num_seqs, q_len, topk] verify selections into per-request union.
            merge_verify_selections(
                topk_3d,
                step["kv_lens_cuda"][:num_seqs],
                oscr.union_selected[:, : q_len * core.idx_topk],
                oscr.union_units,
                oscr.verify_remap,
                unit_tokens=desc.unit_tokens,
            )

            # 3. Launch resolve + host->GPU fetch for this owner layer, immediately followed on
            #    `_sparse_fetch_stream` by async cross-layer prefetch for all follower layers.
            self._fetch_fork.record()
            with torch.cuda.stream(fetch_stream):
                self._fetch_fork.wait()
                if (
                    offload_state.prepared
                    and offload_state.batch is not None
                    and offload_state.history_lengths is not None
                ):
                    # Single-pass history unit selection and inactive-row clear before fetch.
                    fused_select_sparse_history_units(
                        oscr.union_selected,
                        oscr.req_ids,
                        offload_state.batch_rows,
                        offload_state.active_request_count,
                        oscr.union_units,
                        offload_state.history_lengths,
                        offload_state.selected_history_units,
                        unit_tokens=desc.unit_tokens,
                        masks=None,
                        masks_out=offload_state.selected_unit_masks,
                    )
                    fetched = offload_state.fetched_indices[len(desc.buffer_ids)]
                    if L.index not in offload_state.out_slots:
                        offload_state.out_slots[L.index] = tuple(
                            offload_state.batch.sparse_out_slots(list(desc.buffer_ids))
                        )
                    f_stream = CudaStream(torch.cuda.current_stream().cuda_stream)
                    mask_kwargs = (
                        {}
                        if offload_state.selected_unit_masks is None
                        else {"unit_masks": offload_state.selected_unit_masks}
                    )
                    if desc.selection_owner is None:
                        offload_state.batch.fetch_sparse_pages(
                            buffers=desc.buffer_ids,
                            selected=offload_state.selected_history_units,
                            out=fetched,
                            stream=f_stream,
                            **mask_kwargs,
                        )
                    else:
                        if desc.selection_owner == L.index:
                            offload_state.batch.resolve_sparse_selection(
                                buffers=desc.buffer_ids,
                                selected=offload_state.selected_history_units,
                                stream=f_stream,
                                **mask_kwargs,
                            )
                        offload_state.batch.fetch_resolved_pages(
                            buffers=desc.buffer_ids,
                            selected=offload_state.selected_history_units,
                            out=fetched,
                            stream=f_stream,
                        )
                else:
                    fetched = mgr.fetch_sparse_indices(
                        offload_state,
                        L.index,
                        oscr.union_selected,
                        oscr.req_ids,
                        oscr.union_units,
                    )
                self._fetch_join_events[0].record()
                for m_idx, follower_layer in enumerate(plan.prefetch_followers, start=1):
                    mgr.copy_resolved_sparse_pages(offload_state, follower_layer)
                    self._fetch_join_events[m_idx].record()

            if overlap_indexer_q:
                self._latent_join.wait()
            else:
                _run_query_and_append(wait_write=False)

            self._fetch_join_events[0].wait()

            # 4. Remap union + in-flight arena slots to [rows, topk] and run FlashMLA over arena.
            fetched_data = fetched[:, data_slot, :]
            if oscr.group_arena_slots is not None:
                group_offsets = core._offload_group_offsets.get(L.index, (0,))
                fused_remap_verify_slots_group(
                    fetched_data,
                    in_flight_data,
                    offload_state.batch_rows[:num_seqs],
                    offload_state.history_lengths,
                    topk_3d,
                    oscr.verify_remap,
                    oscr.group_arena_slots,
                    group_offsets,
                    unit_tokens=desc.unit_tokens,
                )
                owner_slots = oscr.group_arena_slots[0]
            else:
                remap_verify_slots(
                    fetched_data,
                    in_flight_data,
                    offload_state.batch_rows[:num_seqs],
                    offload_state.history_lengths,
                    topk_3d,
                    oscr.verify_remap,
                    oscr.arena_slots,
                    unit_tokens=desc.unit_tokens,
                )
                owner_slots = oscr.arena_slots
            lat = flash_mla_sparse_decode(
                s.fused_q, arena_kv, owner_slots, s.offload_sched, core.softmax_scale, None,
                topk_length=s.topk_len, s_q=s.seq_len_q,
            )  # fmt: skip
            return mla_v_up_fp8_block_scale_linear(
                lat, L.v_b_t, L.wo, L.wo_s, use_pdl=core._use_pdl
            )

        latent = None
        latent_on_main = L.owner and L.indexer is None and capturing

        def select():
            nonlocal latent
            if L.indexer is not None and not skip_gen:
                self._indexer(step, x, pos, L, topk_buf, False, kw=kw, keys_ready=keys_ready)
            if latent_on_main:
                latent = self._latent(x, L, s.nope_lat)
                self._latent_ready.record()
            return convert_req_index_to_global(
                req_idx, step["block_table"], topk_buf, step["tokens_per_block"], core.idx_topk,
                core._stride_factor, core._pool_row[L.kv_source],
            )  # fmt: skip

        def query():
            q = cute_dsl_fp8_block_scale_linear(x, L.wq, L.wq_s)
            q3 = torch.reshape(q, [rows, core.heads, core.qk_dim])
            ssmax_scaling_fused_q(
                q3, pos, L.ssmax_s, L.ssmax_b, q3, fq[..., core.kv_lora :], L.rope
            )
            bmm_out(
                torch.transpose(q3[..., : L.nope], 0, 1), L.k_b,
                torch.transpose(fq[..., : core.kv_lora], 0, 1),
            )  # fmt: skip
            if L.owner:
                if latent_on_main:
                    self._latent_ready.wait()
                    lat = latent
                else:
                    lat = self._latent(x, L, s.nope_lat)
                ds_mla_rope_append(
                    lat, fq, pos, core._rope.indexer, req_idx,
                    step["block_table"], step["latent_pool"], core._pool_row[L.index], L.rope,
                )  # fmt: skip

        slots, _ = _run_parallel_in_capture(
            select, query, self._latent_fork, self._latent_join, side
        )
        lat = flash_mla_sparse_decode(
            s.fused_q, step["latent_kv"], slots, s.sched, core.softmax_scale, None,
            topk_length=s.topk_len, s_q=s.seq_len_q,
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
        offload_scratch = None
        if core._offloaded_layers:
            i32 = dict(dtype=torch.int32, device=dev)
            q_len = max(1, rows // max(num_seqs, 1))
            verify_tokens = getattr(core._derived_for, "_ml4_verify_tokens", q_len)
            fetch_width = verify_tokens * core.idx_topk
            max_group_size = max(1, int(getattr(core, "_offload_max_group_size", 1)))
            group_arena_slots = torch.empty([max_group_size, rows, core.idx_topk], **i32)
            arena_slots = group_arena_slots[0]
            offload_scratch = SimpleNamespace(
                num_seqs=num_seqs,
                q_len=q_len,
                union_selected=torch.full([num_seqs, fetch_width], -1, **i32),
                union_units=torch.empty([num_seqs], **i32),
                verify_remap=torch.empty([num_seqs, q_len, core.idx_topk], **i32),
                arena_slots=arena_slots,
                group_arena_slots=group_arena_slots,
                req_ids=torch.arange(num_seqs, **i32),
                write_slots_tok=torch.empty([rows], **i32),
            )
        q_len_dec = rows // num_seqs
        # Use grouped FlashMLA s_q=q_len at high batch (rows >= _FLASHMLA_GROUPED_MIN_ROWS);
        # keep s_q=1 with exact per-token _selection_lengths for smaller batches.
        grouped_sq = q_len_dec if (q_len_dec > 1 and rows >= _FLASHMLA_GROUPED_MIN_ROWS) else 1
        topk_len_dec = (
            torch.clamp(step["kv_lens_cuda"][:num_seqs], 0, core.idx_topk)
            if grouped_sq > 1
            else _selection_lengths(step["kv_lens_cuda"][:num_seqs], q_len_dec, core.idx_topk)
        )
        scratch = SimpleNamespace(
            fused_q=torch.empty([rows, _FLASH_MLA_HEADS, core.lat_dim], dtype=h.dtype, device=dev),
            nope_lat=torch.zeros([rows, core.lat_dim], dtype=h.dtype, device=dev),
            sched=get_mla_metadata()[0],
            offload_sched=get_mla_metadata()[0] if core._offloaded_layers else None,
            offload=offload_scratch,
            seq_len_q=grouped_sq,
            topk_len=topk_len_dec,
        )

        x = flashinfer_rmsnorm(h, self._norm0, core.eps)
        residual = h if inputs_embeds is None else h.clone()
        spec_metadata = kwargs.get("spec_metadata")
        for layer_idx, L in enumerate(self._layers):
            o, residual = flashinfer_fused_add_rmsnorm(
                self._attention(step, L, x, pos, req_idx, topk_buf, scratch, skip_gen, capturing),
                residual,
                L.ffn_norm,
                core.eps,
            )
            if L.moe is None:
                x, residual = flashinfer_fused_add_rmsnorm(
                    self._dense(o, L), residual, L.next_norm, core.eps
                )
            else:
                x, residual = self._moe(o, L, residual, counts)
            if spec_metadata is not None:
                spec_metadata.maybe_capture_hidden_states(layer_idx, residual)
        if not capturing and core._offloaded_layers and dev.type == "cuda":
            # Release transient eager-warmup slabs before graph capture enters a private pool.
            del topk_buf, scratch, offload_scratch
            if (
                not torch.cuda.is_current_stream_capturing()
                and (torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))
                > _DECODE_WARMUP_FLUSH_THRESHOLD_BYTES
            ):
                torch.cuda.empty_cache()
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
    """SM107 DEP BF16 DSpark backbone and fused recurrent Markov head."""

    _supports_raw_greedy_markov = True

    def __init__(self, shell, draft_config, *, cublas_op=None):
        super().__init__(shell, draft_config, cublas_op=cublas_op)
        self._raw_base_logits_for_greedy = False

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
        for i in range(self._num_attn_layers):
            prefix = f"l{i}_draft_"
            kv_b = w[prefix + "wkv_b"].view(core.heads, core.nope + core.v_dim, core.kv_lora)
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


class ModelingV2MistralLarge4Nvfp4Sm107Dep(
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
            "mistral_large_4_nvfp4__sm_107__dep", model_config, llm_args, compute_capability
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
        self._use_pdl = get_env_enable_pdl()
        self.runtime_hooks = build_dep_runtime_hooks(
            model_config.mapping,
            use_cuda_graph=model_config.use_cuda_graph,
            enable_attention_dp=model_config.mapping.enable_attention_dp,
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
            # The drafter attends only the last `window` rows of its context, so
            # its pool may drop older pages when block reuse is disabled.
            draft_cfg.draft_kv_read_window = self.draft_model.window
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
