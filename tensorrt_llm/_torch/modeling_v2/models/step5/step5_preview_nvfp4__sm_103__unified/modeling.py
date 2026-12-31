# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: step5-preview-nvfp4 / sm_103 / unified -- one forward for every
parallel layout admitted by the Step-5 router.

Step-5-Preview, ModelOpt NVFP4 export: 92 decoder layers, hidden 4096, an fp32 residual
stream with zero-centred fp32 RMSNorms (`x / rms(x) * (1 + w)`). Attention is GQA, 64
query heads over 4 KV heads of 192, with a per-head QK norm and a per-head sigmoid output
gate. Layers repeat [sliding x 3, full]: the 69 sliding layers attend over the newest 512
keys with full RoPE at theta 1e4; the 23 full layers (3, 7, ..., 91) rotate the leading
64 dims at theta 1e7 and attend sparsely -- an indexer scores 8-token regions and each
query attends its top-512 regions plus its own. Layers 0-2 and 91 run a dense clamped
SwiGLU; 3-90 run 352 routed experts (top-8, sigmoid router with a selection-only bias,
weights renormalized and scaled by 3.0) beside a shared expert, with a SwiGLU limit
of 7.0. The routed experts of 3-87 are NVFP4 (W4A4), the rest bf16.

The weight shapes come from the engine's `Mapping` (weights.py); the layout is settled
once, in `post_load_weights`, rather than by branching in the forward:

* **Attention TP** (attention DP off): each rank runs its share of the heads over every
  token -- 16 query heads, one KV head, one indexer provider group at TP4 -- and its
  slice of each dense MLP and shared expert. The attention projection produces BF16
  partials. On supported small batches it can write these directly to multicast slots
  for the residual, norm and FP4 quantization kernel. Each MoE rank owns a window of
  experts and an intermediate slice of each expert in its window. Both axes share a
  single output reduction with the shared expert, including MoE TP4 x EP2 and TP2 x EP4
  within an eight-rank attention group.

* **Attention DP**: each rank runs every head and the whole shared expert over its own
  requests; the routed experts are a round trip -- pad to the group's largest token
  count, `comm/allgather`, route and run this rank's experts over the gathered set,
  `comm/reducescatter` the fp32 partials back.

The FP32 residual update and zero-centred RMSNorm share an epilogue.
The final norm reads the residual rounded to BF16 first, as the
reference does.

**Head widths.** The packed QKV workspace uses 256 columns per head, with the last
64 zeroed. Sliding and draft layers use 256-wide cache pages for `thop_attention`.
Its `q_scaling` of sqrt(192/256) restores the 192^-0.5 softmax scale. Sparse attention
takes that scale directly and reads the first 192 columns of 192- or 256-wide pages.
The output projection consumes 192 columns per head.

**Sparse layers** keep the indexer's per-token proxy key and logits (`[k | z]`) and
one summary per completed 8-token region in the BF16 pools of `Step5CacheManager`.
A step stores its tokens' K/V during QK normalization or with `qsa_paged_kv_store`
and `[k | z]` rows, summarizes every region one of its tokens completes
(`csa_region_compress`), scores each query against the summaries of the regions before
its own, selects the top 512 with `csa_select` (ties favor the lower region), and
attends to the selected regions and the current region with `sparse_gqa`.
Each selection row holds the current
region's 8 positions first, then the regions' (`-1` past the query and in unused slots).

**Images** (vision.py). A prefill step whose requests carry images runs the vision tower
over their tiles in the shell, eagerly, before the step: its rows replace the embeddings
of the step's `<im_patch>` tokens (id 128001, in vocabulary, so the shell publishes it as
`multimodal_token_ids`), and the targets read the spliced embedding as `inputs_embeds`.
A step without images, every decode step among them, runs as it would without them.
"""

import math
import os
from dataclasses import replace
from functools import partial
from typing import Callable, NamedTuple

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner
from tensorrt_llm._torch.distributed.ll_exchange import create_tp_key_exchange
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import step_contract_enabled
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import allreduce, allreduce_group_args
from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import mnnvl_workspace_args
from tensorrt_llm._torch.modeling_v2.catalog.comm.moe_alltoall import (
    alltoall_rounds,
    moe_alltoall_combine,
    moe_alltoall_combine_rows,
    moe_alltoall_dispatch,
    moe_alltoall_workspace,
)
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.multimodal import (
    MultimodalEncoderSpec,
    MultimodalModelForCausalLM,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, InGraph
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.speculative.vocab_parallel import vocab_parallel_argmax_enabled
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy

from . import weights as _weights
from .cache_manager import Step5CacheManager
from .kernels.nvlink5_collectives import MAX_DECODE_ROWS as _NVLINK_MAX_DECODE_ROWS
from .kernels.nvlink5_collectives import MAX_TP4_BF16_ROWS as _NVLINK_MAX_TP4_BF16_ROWS
from .kernels.nvlink5_collectives import Step5Nvlink5Collectives, build_step5_nvlink5_collectives
from .kernels.step5_bf16_moe_cute import (
    Step5Bf16MoeWorkspace,
    repack_fc1_up_gate_to_block_major_k,
    repack_fc2_to_block_major_k,
)
from .kernels.step5_lowm_mm import repack_cutlass_to_trtllm_gen_nvfp4
from .kernels.step5_mnnvl_ar_cute import MAX_SLOT_ROWS as _MNNVL_MAX_SLOT_ROWS
from .kernels.step5_mnnvl_ar_cute import Step5MnnvlArRuntime, build_step5_mnnvl_ar_runtime
from .kernels.step5_nvls_prefill_ar_cute import Step5NvlsPrefillRuntime
from .kernels.step5_prefill_ipc_cute import Step5PrefillIpcRuntime, build_step5_prefill_ipc_runtime
from .kernels.step5_router_topk_cute import MAX_ROUTER_CUTE_ROWS as _ROUTER_CUTE_MAX_ROWS
from .kernels.step5_router_topk_cute import Step5RouterTopkRuntime
from .kernels.step5_tile8_routing_cute import warmup_tile8_tables
from .ops.activation.clamped_swiglu import clamped_swiglu
from .ops.attention.csa import csa_decode_store, csa_prefill_store, csa_select
from .ops.attention.gated_attention import sparse_gqa, swa_decode, swa_prefill, swa_prepare_kv
from .ops.attention.qsa_paged_kv_store import qsa_paged_kv_store
from .ops.comm import collectives
from .ops.elementwise import (
    triton_add_zero_centred_rmsnorm,
    triton_gate_slice_out,
    triton_index_qk_norm_rope_weights,
    triton_pack_dep_fp4_tokens,
    triton_qkv_qk_norm_rope_pad,
    triton_unpack_dep_fp4_tokens,
)
from .ops.linear import step5_bf16_mm
from .ops.moe.experts import bf16_experts, nvfp4_experts
from .ops.moe.fused_moe import fused_moe
from .ops.moe.router import route_experts
from .ops.mtp import (
    Step5StoreFold,
    mtp_add_residual,
    mtp_bf16_projection,
    mtp_embed_dual_norm_concat,
    mtp_fp8_gemv,
    mtp_init_res_norm,
)
from .ops.norm.cuda_tile_rms_norm import cuda_tile_rms_norm
from .speculative import Step5MtpEagleWorker
from .vision import VisionTower

_AR_NONE = int(AllReduceFusionOp.NONE)
_AR_NCCL = int(AllReduceStrategy.NCCL)

# Sliding and draft layers use packed QKV over BF16 pages. RoPE is applied before attention.
_CALL_CONSTANTS = dict(
    quant_mode=0,
    kv_scale_orig_quant=None,
    kv_scale_quant_orig=None,
    output_sf=None,
    k=None,
    v=None,
    is_fused_qkv=True,
    update_kv_cache=True,
    attention_input_type=0,
    is_mla_enable=False,
    mask_type=1,
    attention_sinks=None,
    position_embedding_type=0,
    rotary_inv_freq=None,
    rotary_cos_sin=None,
    rope_dim=0,
    rope_base=10000.0,
    rope_scale_type=0,
    rope_scale=1.0,
    rope_short_m_scale=1.0,
    rope_long_m_scale=1.0,
    rope_max_positions=1024,
    rope_original_max_positions=1024,
    out_scale=None,
    latent_cache=None,
    q_pe=None,
    q_lora_rank=None,
    kv_lora_rank=None,
    qk_nope_head_dim=None,
    qk_rope_head_dim=None,
    v_head_dim=None,
    rope_append=None,
    chunked_prefill_buffer_batch_size=1,
    attention_chunk_size=None,
    softmax_stats_tensor=None,
    sparse_kv_indices=None,
    sparse_kv_offsets=None,
    sparse_attn_indices=None,
    sparse_attn_offsets=None,
    sparse_attn_indices_block_size=0,
    mrope_rotary_cos_sin=None,
    mrope_position_deltas=None,
    helix_position_offsets=None,
    helix_is_inactive_rank=None,
    cross_kv=None,
    relative_attention_bias=None,
    relative_attention_max_distance=0,
    kv_norm_weight=None,
    kv_norm_eps=1e-6,
    skip_correction_threshold=0.0,
)

# The norms' kernel path: the persistent cuTile kernel, zero-centred weights.
_NORM_PERSISTENT = True
_NORM_GATHER = True
_ZERO_CENTRED = True

_SF_VEC = 16
_SF_SWIZZLED = True
# `fused_moe`'s own activation enum: 5 is Swiglu (not the trtllm-gen runner's enum).
_FUSED_MOE_ACT_SWIGLU = 5
# `fp4_block_scale_moe_runner`'s activation / routing enums (pre-routed path ignores routing_method).
_TG_ACT_SWIGLU = 0
_TG_ROUTING_METHOD = 1
# Above 4096 rows under attention TP, the concatenated N=5016 [qkvg | idx] GEMM loses cuBLAS wave efficiency.
_FUSED_QKVG_IDX_TP_MAX_ROWS = 4096

# Under attention DP the gathered set reaches world * max_num_tokens, so the expert call
# is chunked; every token is independent through routing, quantization and the expert GEMMs,
# so the chunks re-joined are the whole call.
_MOE_MAX_T = 32768  # capacity: fixed: verified bound of fused_moe / fp4_quantize on SM103

# Region top-k selection: exact set, ties to the lower region id, emitted ascending.
_TOPK_DETERMINISTIC = True

# Per-step device-copy plan and runtime hooks for the Step-5 decoder shell.
_STEP5_COPY_PLAN = CopyPlan(
    merge=frozenset(
        {
            CopySite.GRAPH_INPUT_IDS,
            CopySite.GRAPH_POSITION_IDS,
            CopySite.INPUT_IDS,
            CopySite.INPUT_POSITION_IDS,
            CopySite.ATTN_KV_LENS,
            CopySite.ATTN_PROMPT_LENS,
        }
    ),
    parallel_scatter=True,
    final_flush=InGraph(early_copy=True),
)
# Off by default. Enable steady host preparation for repeated linear MTP decode steps.
_STEP5_STEADY_MTP = os.environ.get("TRTLLM_STEP5_STEADY_MTP", "0") == "1"
# Off by default. Enable the single-KV-head schedule for small GB300 MTP3 batches.
_STEP5_SPARSE_WAVE = os.environ.get("TRTLLM_STEP5_SPARSE_WAVE") == "1"
_STEP5_RUNTIME_HOOKS = RuntimeHooks(
    steady_decode_prepare=_STEP5_STEADY_MTP,
    pack_spec_rng_uploads=_STEP5_STEADY_MTP,
    spec_tail_bookkeep=_STEP5_STEADY_MTP,
    context_onehot_index_fill=_STEP5_STEADY_MTP,
    loop_on_execution_stream=True,
    merge_tuned_tactics_across_ranks=True,
    iteration_timing_one_event=True,
    perf_metrics_timing_side_stream=True,
    kv_cache_manager_cls=Step5CacheManager,
)


def _llama3_inv_freq(inv_freq: torch.Tensor, scaling: dict) -> torch.Tensor:
    """llama3 frequency scaling of `inv_freq`, as the checkpoint's `rope_scaling` block
    defines it. At this checkpoint's factor 1.0 it is the identity up to fp32 rounding."""
    factor = float(scaling["factor"])
    low = float(scaling["low_freq_factor"])
    high = float(scaling["high_freq_factor"])
    original = float(scaling["original_max_position_embeddings"])
    wavelen = 2 * math.pi / inv_freq
    scaled = torch.where(wavelen > original / low, inv_freq / factor, inv_freq)
    smooth = (original / wavelen - low) / (high - low)
    smoothed = (1 - smooth) * scaled / factor + smooth * scaled
    in_band = (wavelen >= original / high) & (wavelen <= original / low)
    return torch.where(in_band, smoothed, scaled)


def _rope_table(theta: float, span: int, scaling, rows: int, device) -> torch.Tensor:
    """`[rows, span]` fp32 `[cos | sin]` table of a NeoX rotation over `span` dims.

    Built as the reference builds its tables -- frequencies and angles in fp32 -- and
    rounded through bf16, the precision the reference stores and rotates with, so the
    rotation matches its arithmetic rather than an fp32 table's."""
    inv = 1.0 / (theta ** (torch.arange(0, span, 2, device=device, dtype=torch.float32) / span))
    if scaling:
        inv = _llama3_inv_freq(inv, scaling)
    angles = torch.outer(torch.arange(rows, device=device, dtype=torch.float32), inv)
    table = torch.cat([angles.cos(), angles.sin()], dim=1)
    return table.to(torch.bfloat16).float().contiguous()


def _rope_key(theta: float, span: int, scaling) -> tuple:
    """A rope table's identity: layers that rotate alike share one table."""
    return (float(theta), int(span), repr(scaling))


def _bf16_cache_view(view: torch.Tensor | None, layer_idx: int, role: str) -> torch.Tensor:
    """Validate a manager-owned cache view once when binding the pools."""
    if view is None or view.dtype != torch.bfloat16:
        raise ValueError(f"Step-5 layer {layer_idx} requires a BF16 {role} buffer")
    return view


class _Bound(NamedTuple):
    """The views a step reads from one KV cache manager.

    `pool_row[i]` is layer i's row of the pool mapping (`layer_offsets`), what the
    attention op indexes. `slot_pool` / `slot_scale` turn the device block offsets of
    the full-attention life cycle into the slot ids the views take; `kz_pool` /
    `kz_scale` do the same for the `[k | z]` pool (identical to `slot_pool` /
    `slot_scale` in 2-pool mode, separate sliding-window pool in 3-pool compact mode).
    The BF16 views cover K and V (HND), per-token `[k | z]` and region summaries."""

    cm: object
    pool_row: dict
    slot_pool: int
    slot_scale: int
    kz_pool: int
    kz_scale: int
    tokens_per_block: int
    regions_per_block: int
    kv: dict[int, tuple[torch.Tensor, torch.Tensor]]
    kz: dict[int, torch.Tensor]
    summary: dict[int, torch.Tensor]
    swa_pool: int | None
    swa_scale: int | None
    swa_kv: dict[int, tuple[torch.Tensor, torch.Tensor]]


class _Layer(NamedTuple):
    """One decoder layer's weights at this rank's share, as the views the ops read: GEMM
    operands are `.t()` views; `norm_next` is the next layer's input norm (None on the
    last layer, which runs the final norm instead). Fields of another layer kind are
    None."""

    index: int
    sliding: bool
    rope_key: tuple
    qkvg: torch.Tensor
    qkvg_idx: torch.Tensor | None
    n_qkvg: int
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    o: torch.Tensor
    norm2: torch.Tensor
    norm_next: torch.Tensor | None
    idx: torch.Tensor | None
    idx_qn: torch.Tensor | None
    idx_kn_w: torch.Tensor | None
    idx_kn_b: torch.Tensor | None
    idx_rope_key: tuple | None
    gu: torch.Tensor | None
    dn: torch.Tensor | None
    limit: float
    router: torch.Tensor | None
    router_nk: torch.Tensor | None
    router_bias: torch.Tensor | None
    sgu: torch.Tensor | None
    sdn: torch.Tensor | None
    shared_limit: float
    fc1: torch.Tensor | None
    fc2: torch.Tensor | None
    gs_in: torch.Tensor | None
    quant_scales: list
    expert_limits: torch.Tensor | None
    expert_limit_scalar: float
    bf16_cute: bool
    tg_w1: torch.Tensor | None
    tg_s1: torch.Tensor | None
    tg_w2: torch.Tensor | None
    tg_s2: torch.Tensor | None
    tg_meta: tuple | None


def _layer_views(core: "Step5PreviewModelingV2") -> list[_Layer]:
    """Every layer's `_Layer`, read off the realized weights and the scalars
    `post_load_weights` derived."""
    d = core.dims
    w = core.w
    cfg = core.text_config
    layers = []
    for i in range(d.num_layers):
        sparse = i in d.sparse_layers
        moe = i in d.moe_layers
        nvfp4 = i in d.nvfp4_layers
        experts: dict = dict(
            fc1=None,
            fc2=None,
            gs_in=None,
            quant_scales=[],
            expert_limits=None,
            expert_limit_scalar=0.0,
            bf16_cute=False,
            tg_w1=None,
            tg_s1=None,
            tg_w2=None,
            tg_s2=None,
            tg_meta=None,
        )
        if moe:
            experts["expert_limits"] = core._expert_limits[i]
            experts["expert_limit_scalar"] = float(cfg.swiglu_limit_for(i))
            if nvfp4:
                gs_in, fc1_global, g2, fc2_global = core._expert_scales[i]
                tg_meta = core._tg_moe_meta.get(i)
                if tg_meta is not None:
                    experts.update(
                        gs_in=gs_in,
                        tg_w1=w[f"l{i}_fc1_w"],
                        tg_s1=w[f"l{i}_fc1_s"].view(torch.float8_e4m3fn),
                        tg_w2=w[f"l{i}_fc2_w"],
                        tg_s2=w[f"l{i}_fc2_s"].view(torch.float8_e4m3fn),
                        tg_meta=tg_meta,
                    )
                else:
                    experts.update(
                        fc1=w[f"l{i}_fc1_w"].view(torch.int64),
                        fc2=w[f"l{i}_fc2_w"].view(torch.int64),
                        gs_in=gs_in,
                        quant_scales=[
                            gs_in,
                            w[f"l{i}_fc1_s"].view(torch.int32),
                            fc1_global,
                            g2,
                            w[f"l{i}_fc2_s"].view(torch.int32),
                            fc2_global,
                        ],
                    )
            else:
                experts.update(
                    fc1=w[f"l{i}_fc1"],
                    fc2=w[f"l{i}_fc2"],
                    bf16_cute=(i in core._bf16_moe_cute_layers),
                )
        qkvg_w = w[f"l{i}_qkvg"]
        qkvg_idx = core._qkvg_idx.get(i) if sparse else None
        layers.append(
            _Layer(
                index=i,
                sliding=d.sliding[i],
                rope_key=core._layer_rope[i],
                qkvg=qkvg_w.t(),
                qkvg_idx=qkvg_idx.t() if qkvg_idx is not None else None,
                n_qkvg=int(qkvg_w.shape[0]),
                q_norm=w[f"l{i}_q_norm"],
                k_norm=w[f"l{i}_k_norm"],
                o=w[f"l{i}_o"].t(),
                norm2=w[f"l{i}_norm2"],
                norm_next=w[f"l{i + 1}_norm1"] if i + 1 < d.num_layers else None,
                idx=w[f"l{i}_idx"].t() if sparse else None,
                idx_qn=w[f"l{i}_idx_qn"] if sparse else None,
                idx_kn_w=w[f"l{i}_idx_kn_w"] if sparse else None,
                idx_kn_b=w[f"l{i}_idx_kn_b"] if sparse else None,
                idx_rope_key=core._index_rope[i] if sparse else None,
                gu=None if moe else w[f"l{i}_gu"].t(),
                dn=None if moe else w[f"l{i}_dn"].t(),
                limit=float(cfg.swiglu_limit_for(i)),
                router=w[f"l{i}_router"].t() if moe else None,
                router_nk=w[f"l{i}_router"] if moe else None,
                router_bias=w[f"l{i}_router_bias"] if moe else None,
                sgu=w[f"l{i}_sgu"].t() if moe else None,
                sdn=w[f"l{i}_sdn"].t() if moe else None,
                shared_limit=float(cfg.swiglu_limit_shared_for(i)),
                **experts,
            )
        )
    return layers


class Step5PreviewModelingV2(DecoderModel):
    """The core: the weights, the derived operands and the layout-dependent collectives;
    builds the prefill and decode targets and dispatches each step to one."""

    def __init__(self, model_config: ModelConfig, composite_config: PretrainedConfig):
        super().__init__(model_config)
        self.composite_config = composite_config
        self.text_config = composite_config.text_config
        cfg = self.text_config
        m = model_config.mapping
        sparse = cfg.sparse_config

        if model_config.quant_config.kv_cache_quant_algo is not None:
            raise ValueError("Step-5 requires a native BF16 KV cache")

        self.dims = _weights.TEXT_WEIGHTS.dims(self)
        self.w = _weights.TEXT_WEIGHTS.declare(self.dims)
        self._embed_tokens = Step5TokenEmbedding(self.w)
        d = self.dims

        self.eps = float(cfg.rms_norm_eps)
        self.window = int(cfg.sliding_window)
        # Heads are zero-padded to the power of two the attention kernels take.
        self.pad_dim = 1 << (d.head_dim - 1).bit_length()
        self.q_scaling = math.sqrt(d.head_dim / self.pad_dim)
        self.softmax_scale = d.head_dim**-0.5
        self.region = int(sparse["region_block_size"])
        self.region_topk = int(sparse["topk"])
        # The indexer's per-head weights are prescaled by heads-per-group^-0.5.
        self.idx_groups = d.kv_heads
        self.idx_heads_per_group = d.idx_heads // d.kv_heads
        self.idx_weight_scale = float(self.idx_heads_per_group) ** -0.5
        self.idx_rope_dim = int(sparse["sparse_indexer_rope_dim"])
        self.topk = int(cfg.moe_top_k)
        self.routed_scale = float(cfg.moe_router_scaling_factor)
        # fused_moe's FC2 + finalize fusion adds each token's top-k expert outputs with
        # atomics, in an order that changes run to run; unfused, a separate finalize
        # reduces them in a fixed order. The engine asks for that with
        # FORCE_DETERMINISTIC=1 or `moe_config.disable_finalize_fusion`. Read here, once,
        # so the forward only passes it on.
        self.moe_fused_finalize = not (
            os.environ.get("FORCE_DETERMINISTIC", "0") == "1"
            or model_config.moe_disable_finalize_fusion
        )

        # Rope geometry per layer: (theta, rotated span, scaling). The span is
        # head_dim * partial_rotary_factor, made even; the indexer rotates its leading
        # `sparse_indexer_rope_dim` dims at the layer's theta and scaling.
        self._layer_rope = {}
        self._index_rope = {}
        self._rope_specs = {}
        for i in range(d.num_layers):
            span = cfg.rotary_dim_for(i)
            span -= span % 2
            theta, scaling = cfg.rope_theta_for(i), cfg.rope_scaling_for(i)
            self._layer_rope[i] = _rope_key(theta, span, scaling)
            self._rope_specs[self._layer_rope[i]] = (theta, span, scaling)
            if i in d.sparse_layers:
                self._index_rope[i] = _rope_key(theta, self.idx_rope_dim, scaling)
                self._rope_specs[self._index_rope[i]] = (theta, self.idx_rope_dim, scaling)
        self._rope: dict = {}
        self._rope_rows = 0

        self.rank = m.rank
        self.dp_size = m.world_size if m.enable_attention_dp else 1
        self.dp_group = list(range(m.world_size))
        # The communicator side of the attention-DP allgather and reduce-scatter: under MPI
        # the plain symbols, with MPI disabled the `_pg` symbols over the TP process group,
        # which spans the DP ranks.
        self.dp_process_group = (
            m.tp_group_pg.boxed() if mpi_disabled() and self.dp_size > 1 else None
        )

        self._bound: _Bound | None = None
        self._expert_scales: dict = {}
        self._expert_limits: dict = {}
        self._qkvg_idx: dict[int, torch.Tensor] = {}
        self._tg_moe_meta: dict[int, tuple] = {}
        self._tg_moe_runner: FP4BlockScaleMoERunner | None = None
        self._tg_moe_runner_decode: FP4BlockScaleMoERunner | None = None
        self._tg_moe_tactic_cache: dict[tuple[bool, int], list[int]] = {}
        # Diagnostic load-time switches (all default ON; set to "0" only for A/B debugging):
        # - TRTLLM_STEP5_MOE_FASTPATH: direct cached C++ fp4_block_scale_moe_runner call bypassing
        #   per-step AutoTuner Python dispatch; set to "0" to force the AutoTuner wrapper.
        # - TRTLLM_STEP5_MOE_DECODE_TUNING: split decode vs prefill MoE tactic cache so decode
        #   uses latency-optimal tactics; set to "0" to share one tactic runner across phases.
        # - TRTLLM_STEP5_SWA_DECODE_CUTE: native D=192 CuTe DSL SWA-512 decode kernel; set to "0"
        #   to compare against the padded D=256 TRT-LLM FMHA decode fallback.
        self._use_moe_fastpath: bool = os.environ.get("TRTLLM_STEP5_MOE_FASTPATH", "1") != "0"
        self._use_moe_decode_tuning: bool = (
            os.environ.get("TRTLLM_STEP5_MOE_DECODE_TUNING", "1") != "0"
        )
        self._use_swa_decode_cute: bool = os.environ.get("TRTLLM_STEP5_SWA_DECODE_CUTE", "1") != "0"
        self._sm103_moe_rows: tuple[int, ...] = ()
        self._use_tile8_tables = False
        self._moe_pdl = get_env_enable_pdl()
        self._bf16_moe_cute_layers: set[int] = set()
        self._bf16_moe_ws: Step5Bf16MoeWorkspace | None = None
        self._weights_transformed: bool = False
        self.tune_max_num_tokens = min(
            _MOE_MAX_T, int(model_config.max_num_tokens or _MOE_MAX_T) * self.dp_size
        )
        self._sum_bf16: Callable | None = None
        self._sum_fp32: Callable | None = None
        self._nvlink: Step5Nvlink5Collectives | None = None
        self._mnnvl_ar: Step5MnnvlArRuntime | None = None
        self._oproj_push = None
        self._nvls_prefill: Step5NvlsPrefillRuntime | None = None
        self._moe_a2a_nvfp4 = None
        self._moe_a2a_bf16 = None
        # Load-time switch for same-NVL72 MNNVL fused Slot AllReduce+RMSNorm+FP4
        # (TEP4/TEP8/TEP16); defaults to on ("1"). Set "0" only to isolate
        # single-node NVLink-5 IPC / NCCL fallback behavior.
        self._use_mnnvl_ar: bool = os.environ.get("TRTLLM_STEP5_MNNVL_AR", "1") != "0"
        # Load-time switch for Wide-EP NVLinkOneSided sentinel All-to-All on
        # DEP8/DEP16/DEP32; defaults to on ("1"). Set "0" for AllGather/RS A/B.
        self._use_dep_a2a: bool = os.environ.get("TRTLLM_STEP5_DEP_A2A", "1") != "0"
        # Load-time switch to enable NVLinkOneSided All-to-All on single-node DEP4 prefill
        # (max_rows > _NVLINK_MAX_DECODE_ROWS); decode (<= 256) stays on Lamport packed AG/RS.
        self._use_dep4_a2a: bool = os.environ.get("TRTLLM_STEP5_DEP4_A2A", "1") != "0"
        self._prefill_ipc: Step5PrefillIpcRuntime | None = None
        # Load-time switch for TP4 prefill NVLink-5 IPC algorithm; defaults to
        # "2stage_mcst" (fastest verified path on GB300). Change only for A/B
        # diagnostics against other prefill IPC variants.
        self._prefill_tp4_algo: str = os.environ.get("TRTLLM_STEP5_PREFILL_TP4_ALGO", "2stage_mcst")
        # Load-time switch for TP4 Lamport fused MoE-output AllReduce+RMSNorm;
        # defaults to on ("1"). Set "0" only to isolate NCCL fallback behavior.
        self._use_tp4_lamport_moe: bool = os.environ.get("TRTLLM_STEP5_TP4_LAMPORT_MOE", "1") != "0"
        self._router_cute: Step5RouterTopkRuntime | None = None
        self._side_stream: torch.cuda.Stream | None = None
        self._side_fork: torch.cuda.Event | None = None
        self._side_join: torch.cuda.Event | None = None
        self._prefill: "PrefillTarget | None" = None
        self._decode: "DecodeTarget | None" = None

    @property
    def embed_tokens(self) -> nn.Module:
        return self._embed_tokens

    def post_load_weights(self) -> None:
        """Derive what the targets read, then build them, now that the weights are real.

        Named for the shell hook that drives it; DecoderModel has no such hook. The
        attention-TP sums and NVLink-5 IPC workspaces are chosen here, once, on every rank
        in the same order: building an IPC workspace is collective over the TP group.
        """
        d = self.dims
        w = self.w
        device = w["embed"].device
        window = slice(d.expert_offset, d.expert_offset + d.local_experts)
        for i in d.moe_layers:
            limit = float(self.text_config.swiglu_limit_for(i))
            self._expert_limits[i] = torch.full(
                (d.local_experts,), limit, dtype=torch.float32, device=device
            )
        for i in d.nvfp4_layers:
            isc1, isc2 = w[f"l{i}_e_isc1"], w[f"l{i}_e_isc2"]
            # One quantization of the hidden states feeds FC1 of every expert on every
            # rank, so its activation scale is one value; ModelOpt calibrated the same
            # value for every expert and for the up and gate halves of FC1, whose weight
            # global scales FC1 also reads as one.
            if not torch.equal(isc1, w[f"l{i}_e_isc1_up"]) or not torch.equal(
                w[f"l{i}_e_ws2_1"], w[f"l{i}_e_ws2_1_up"]
            ):
                raise ValueError(f"layer {i}: the FC1 halves carry different NVFP4 scales")
            isc1_one = isc1.max()
            isc2_one = isc2.max()
            gs_in = (1.0 / isc1_one).reshape(()).contiguous()
            g2 = (1.0 / isc2_one).reshape(()).contiguous()
            fc1_global = (isc1_one * w[f"l{i}_e_ws2_1"][window]).contiguous()
            fc2_global = (isc2_one * w[f"l{i}_e_ws2_2"][window]).contiguous()
            self._expert_scales[i] = (gs_in, fc1_global, g2, fc2_global)

        # One-shot in-place weight transforms: `model_hooks.walk_full_post_load` visits the
        # composite, the decoder shell, and this core module in turn, so `post_load_weights`
        # runs more than once per load. Guard irreversible transforms with `_weights_transformed`
        # (matching `model_hooks.reset_weights_transformed`) so weights are never double-repacked.
        if not self._weights_transformed:
            # Concatenate [qkvg; idx] in-place per sparse layer (zero extra VRAM: w[qkvg] and
            # w[idx] become 0-copy contiguous slices of the fused buffer).
            self._qkvg_idx = {}
            for i in d.sparse_layers:
                qkvg_w = w[f"l{i}_qkvg"].data
                idx_w = w[f"l{i}_idx"].data
                n_qkvg = qkvg_w.shape[0]
                fused = torch.cat((qkvg_w, idx_w), dim=0).contiguous()
                w[f"l{i}_qkvg"].data = fused[:n_qkvg]
                w[f"l{i}_idx"].data = fused[n_qkvg:]
                self._qkvg_idx[i] = fused

            # Repack NVFP4 MoE weights in-place to trtllm-gen layout on SM10x when fused
            # finalize is allowed (zero extra VRAM: overwrites each layer's weight buffers in place).
            self._tg_moe_meta = {}
            use_tg_moe = (
                self.moe_fused_finalize
                and device.type == "cuda"
                and torch.cuda.get_device_capability(device)[0] == 10
                and d.moe_inter % 128 == 0
            )
            if use_tg_moe and d.nvfp4_layers:
                perm_cache: dict = {}
                for i in d.nvfp4_layers:
                    _, fc1_global, g2, fc2_global = self._expert_scales[i]
                    tg_w1, tg_s1, tg_w2, tg_s2 = repack_cutlass_to_trtllm_gen_nvfp4(
                        w[f"l{i}_fc1_w"].data,
                        w[f"l{i}_fc1_s"].data,
                        w[f"l{i}_fc2_w"].data,
                        w[f"l{i}_fc2_s"].data,
                        perm_cache,
                    )
                    w[f"l{i}_fc1_w"].data = tg_w1
                    w[f"l{i}_fc1_s"].data = tg_s1.view(torch.uint8)
                    w[f"l{i}_fc2_w"].data = tg_w2
                    w[f"l{i}_fc2_s"].data = tg_s2.view(torch.uint8)
                    limit = float(self.text_config.swiglu_limit_for(i))
                    self._tg_moe_meta[i] = (
                        (fc1_global * g2).contiguous(),
                        fc1_global.contiguous(),
                        fc2_global.contiguous(),
                        (limit / fc1_global.clamp_min(1e-30)).contiguous(),
                    )
                self._tg_moe_runner = FP4BlockScaleMoERunner(
                    d.num_experts,
                    self.topk,
                    None,
                    None,
                    d.moe_inter,
                    d.expert_offset,
                    d.local_experts,
                    None,
                    _TG_ROUTING_METHOD,
                    True,
                    _TG_ACT_SWIGLU,
                    tune_max_num_tokens=self.tune_max_num_tokens,
                )
                self._tg_moe_runner_decode = (
                    FP4BlockScaleMoERunner(
                        d.num_experts,
                        self.topk,
                        None,
                        None,
                        d.moe_inter,
                        d.expert_offset,
                        d.local_experts,
                        None,
                        _TG_ROUTING_METHOD,
                        True,
                        _TG_ACT_SWIGLU,
                        tune_max_num_tokens=self.tune_max_num_tokens,
                        decode_tuning=True,
                    )
                    if self._use_moe_decode_tuning
                    else None
                )
                self._tg_moe_tactic_cache.clear()
                self._use_tile8_tables = (
                    self._use_moe_fastpath
                    and self.dp_size == 1
                    and (d.attn_tp, d.moe_tp, d.moe_ep, d.local_experts) == (4, 1, 4, 88)
                    and (d.hidden, d.moe_inter, d.num_experts, self.topk) == (4096, 1536, 352, 8)
                    and device.type == "cuda"
                    and torch.cuda.get_device_capability(device) == (10, 3)
                )
                if self._use_tile8_tables:
                    warmup_tile8_tables(device, self._moe_pdl)
                # Opt in for low-row TP8 decode on builds with the SM103 MoE extension.
                if (
                    os.environ.get("TRTLLM_STEP5_MOE_LOWM", "0") == "1"
                    and self.dp_size == 1
                    and d.attn_tp == 8
                    and (d.hidden, d.num_experts, self.topk) == (4096, 352, 8)
                    and (d.moe_tp, d.moe_ep, d.moe_inter) in ((1, 8, 1536), (2, 4, 768))
                    and hasattr(torch.ops.trtllm, "sm103_lowm_moe_supported")
                    and torch.ops.trtllm.sm103_lowm_moe_supported()
                ):
                    self._sm103_moe_rows = (4, 8, 16)

            # Repack BF16 MoE layers (Layers 88-90) in-place to BlockMajorK for SM103 CuTe DSL.
            self._bf16_moe_cute_layers = set()
            use_cute_bf16_moe = (
                self.moe_fused_finalize
                and device.type == "cuda"
                and torch.cuda.get_device_capability(device)[0] == 10
                and d.hidden % 1024 == 0
                and d.moe_inter % 128 == 0
                and 1 <= d.local_experts <= 512
                and bool(d.bf16_expert_layers)
            )
            if use_cute_bf16_moe:
                for i in d.bf16_expert_layers:
                    w[f"l{i}_fc1"].data = repack_fc1_up_gate_to_block_major_k(w[f"l{i}_fc1"].data)
                    w[f"l{i}_fc2"].data = repack_fc2_to_block_major_k(w[f"l{i}_fc2"].data)
                    self._bf16_moe_cute_layers.add(i)
                # Pre-allocate persistent CUDA-graph-safe workspace covering decode & verify batches
                # (including Wide-EP DEP8/DEP16/DEP32 receive buffers up to 4096 rows).
                bf16_ws_rows = max(1024, min(4096, self.dp_size * 256))
                self._bf16_moe_ws = Step5Bf16MoeWorkspace(
                    bf16_ws_rows, d.hidden, d.moe_inter, self.topk, d.local_experts, device
                )
            self._weights_transformed = True

        if self.model_config.max_seq_len:
            self._ensure_rope(int(self.model_config.max_seq_len), device)
        self._sum_bf16, self._sum_fp32 = _tp_sums(self)
        if (
            self._mnnvl_ar is None
            and self._use_mnnvl_ar
            and device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] == 10
            and d.hidden == 4096
            and self.dp_size == 1
            and d.attn_tp in (4, 8, 16)
        ):
            self._mnnvl_ar = build_step5_mnnvl_ar_runtime(
                self.model_config.mapping, max_rows=_MNNVL_MAX_SLOT_ROWS
            )
            # Opt in to projection multicast for short decode batches. Lower the default
            # 128-row ceiling to reserve fewer compiled tactics on smaller deployments.
            if (
                self._mnnvl_ar is not None
                and d.attn_tp in (4, 8)
                and os.environ.get("TRTLLM_STEP5_OPROJ_PUSH") == "1"
            ):
                from .kernels.step5_oproj_push import Step5OprojPushRuntime

                max_rows = int(os.environ.get("TRTLLM_STEP5_OPROJ_PUSH_MAX_ROWS", "128"))
                self._oproj_push = Step5OprojPushRuntime(self.model_config.mapping, max_rows)
                self._oproj_push.warmup()
        if (
            self._moe_a2a_nvfp4 is None
            and self._use_dep_a2a
            and device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] == 10
            and (self.dp_size >= 8 or (self.dp_size == 4 and self._use_dep4_a2a))
            and d.moe_ep == self.model_config.mapping.world_size
            and d.hidden == 4096
        ):
            from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

            if not self.model_config.mapping.is_multi_node() or MnnvlMemory.supports_mnnvl():
                a2a_cap = min(8192, _MOE_MAX_T // self.dp_size)
                a2a_bf16_cap = min(2048, 16384 // self.dp_size)
                self._moe_a2a_nvfp4 = moe_alltoall_workspace(
                    self.model_config.mapping,
                    num_slots=d.num_experts,
                    top_k=self.topk,
                    max_tokens_per_rank=a2a_cap,
                    hidden_size=d.hidden,
                    payload="NVFP4",
                )
                if d.bf16_expert_layers:
                    self._moe_a2a_bf16 = moe_alltoall_workspace(
                        self.model_config.mapping,
                        num_slots=d.num_experts,
                        top_k=self.topk,
                        max_tokens_per_rank=a2a_bf16_cap,
                        hidden_size=d.hidden,
                        payload="BF16",
                    )
        if (
            self._nvlink is None
            and device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] == 10
            and d.hidden == 4096
            and self.topk == 8
        ):
            if d.attn_tp == 4 and self.dp_size == 1:
                self._nvlink = build_step5_nvlink5_collectives(self.model_config.mapping, "tp4")
            elif self.dp_size == 4:
                self._nvlink = build_step5_nvlink5_collectives(self.model_config.mapping, "dep4")
        # Prefer hardware NVLS for prefill by default. Disable to measure the IPC fallback.
        if (
            self._nvls_prefill is None
            and os.environ.get("TRTLLM_STEP5_NVLS_PREFILL", "1") != "0"
            and device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] == 10
            and d.hidden == 4096
            and self.model_config.mapping.tp_size in (4, 8, 16)
        ):
            self._nvls_prefill = Step5NvlsPrefillRuntime.from_mapping(
                self.model_config.mapping, zc_max_rows=16384
            )
        # Load-time switch for SM103 NVLink-5 pipelined Lamport prefill IPC;
        # defaults to on ("1"). Skipped when hardware NVLS prefill runtime is active
        # (saves 634 MiB/GPU symmetric workspace). Set "0" only to isolate NCCL fallback.
        if (
            self._nvls_prefill is None
            and self._prefill_ipc is None
            and os.environ.get("TRTLLM_STEP5_PREFILL_IPC", "1") != "0"
            and device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] == 10
            and d.hidden == 4096
        ):
            if d.attn_tp == 4 and self.dp_size == 1:
                self._prefill_ipc = build_step5_prefill_ipc_runtime(
                    self.model_config.mapping, "tp4"
                )
            elif self.dp_size == 4:
                self._prefill_ipc = build_step5_prefill_ipc_runtime(
                    self.model_config.mapping, "dep4"
                )
        # Load-time switch for SM103 fused CuTe DSL MoE router+top-k kernel;
        # defaults to on ("1"). Set "0" only for parity/fallback diagnostics.
        if (
            self._router_cute is None
            and os.environ.get("TRTLLM_STEP5_ROUTER_CUTE", "1") != "0"
            and device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] == 10
            and d.hidden == 4096
            and d.num_experts % 32 == 0
            and 1 <= self.topk <= 10
            and bool(d.moe_layers)
        ):
            self._router_cute = Step5RouterTopkRuntime.create(
                device=device,
                num_experts=d.num_experts,
                k_extent=d.hidden,
                max_tokens=_ROUTER_CUTE_MAX_ROWS,
                max_top_k=max(self.topk, 10),
            )
            self._router_cute.warmup(top_k=self.topk)
        if self._side_stream is None and device.type == "cuda":
            self._side_stream = torch.cuda.Stream(device=device, priority=0)
            self._side_fork = torch.cuda.Event()
            self._side_join = torch.cuda.Event()
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)

    def _ensure_rope(self, rows: int, device) -> None:
        """Every distinct rope table at `rows` positions or more. A row depends only on
        its own index, so rebuilding at a larger size changes no existing row."""
        if rows <= self._rope_rows:
            return
        self._rope = {
            key: _rope_table(theta, span, scaling, rows, device)
            for key, (theta, span, scaling) in self._rope_specs.items()
        }
        self._rope_rows = rows

    def _bind(self, md) -> None:
        """Bind to one KV cache manager: take every pool view from it.

        Once per manager, not per model: with capacity estimation the engine builds a
        throwaway manager, warms up, shuts it down and builds the real one on the same
        module, and a view held across the swap dangles silently."""
        cm = md.kv_cache_manager
        assert cm is not None, "a paged KV cache is required"
        assert not torch.cuda.is_current_stream_capturing(), (
            f"the KV cache manager changed to {type(cm).__name__} during CUDA graph capture"
        )
        d = self.dims

        def kv_pool(i: int) -> torch.Tensor:
            pool = _bf16_cache_view(cm.get_kv_slot_buffers(i, kv_layout="HND"), i, "KV")
            widths = (d.head_dim, self.pad_dim) if i in d.sparse_layers else (self.pad_dim,)
            if (
                pool.ndim != 5
                or pool.shape[1:4] != (2, d.kv_heads, cm.tokens_per_block)
                or pool.shape[-1] not in widths
                or pool.stride(-1) != 1
            ):
                raise ValueError(
                    f"Step-5 layer {i} requires HND KV pages of width {widths}, got {pool.shape}"
                )
            return pool

        pool_row = {i: cm.layer_offsets[i] for i in range(d.num_layers)}
        if d.mtp_layers:
            # All active MTP heads (L92..L94) share Layer 92's SWA-512 KV pool row.
            assert d.num_layers in cm.layer_offsets, (
                f"Step-5 MTP expects shared KV layer {d.num_layers} in Step5CacheManager"
            )
            pool_row[d.num_layers] = cm.layer_offsets[d.num_layers]
            kv_pool(d.num_layers)
        first = d.sparse_layers[0]
        slot_pool, slot_scale = cm.get_block_offset_slot_scale(first)
        kz_pool, kz_scale = cm.get_block_offset_slot_scale_kz()
        kv, kz, summary = {}, {}, {}
        for i in d.sparse_layers:
            pool = kv_pool(i)
            kv[i] = (pool[:, 0], pool[:, 1])
            kz[i] = _bf16_cache_view(cm.get_index_kz_buffer(i), i, "index K/Z")
            summary[i] = _bf16_cache_view(cm.get_index_summary_buffer(i), i, "index summary")
        sliding_layers = [i for i in range(d.num_layers) if d.sliding[i]]
        swa_pool: int | None = None
        swa_scale: int | None = None
        swa_kv = {}
        if sliding_layers:
            swa_pool, swa_scale = cm.get_block_offset_slot_scale(sliding_layers[0])
            for i in sliding_layers:
                pool = kv_pool(i)
                swa_kv[i] = (pool[:, 0], pool[:, 1])
        self._bound = _Bound(
            cm=cm,
            pool_row=pool_row,
            slot_pool=int(slot_pool),
            slot_scale=int(slot_scale),
            kz_pool=int(kz_pool),
            kz_scale=int(kz_scale),
            tokens_per_block=int(cm.tokens_per_block),
            regions_per_block=int(cm.tokens_per_block) // self.region,
            kv=kv,
            kz=kz,
            summary=summary,
            swa_pool=int(swa_pool) if swa_pool is not None else None,
            swa_scale=int(swa_scale) if swa_scale is not None else None,
            swa_kv=swa_kv,
        )

    def _select_target(self, attn_metadata) -> "PrefillTarget | DecodeTarget":
        """Which target runs this step: decode iff there are no context rows. One host
        integer read: a decode CUDA graph is a per-capture constant environment."""
        return self._decode if attn_metadata.num_contexts == 0 else self._prefill

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        return_pre_norm_residual: bool = False,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        md = attn_metadata
        # The rope tables cover the engine's max_seq_len (an unchecked out-of-bounds read
        # otherwise), and the pool views follow the manager; both fixed by the first step
        # on a manager, before any capture.
        self._ensure_rope(md.max_seq_len, self.w["embed"].device)
        if self._bound is None or md.kv_cache_manager is not self._bound.cm:
            self._bind(md)
        return self._select_target(md).forward(
            md,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_pre_norm_residual=return_pre_norm_residual,
        )

    def _dp_counts(self, md, num_tokens: int) -> tuple[int, ...]:
        """Per-rank token counts across the attention-DP group (empty tuple when dp_size == 1)."""
        if self.dp_size == 1:
            return ()
        counts = tuple(int(n) for n in md.all_rank_num_tokens)
        assert len(counts) == self.dp_size, (counts, self.dp_size)
        assert counts[self.rank] == num_tokens, (
            f"rank {self.rank} holds {num_tokens} rows but all_rank_num_tokens says "
            f"{counts[self.rank]} ({counts}); the collectives would gather the wrong split"
        )
        return counts

    def _dp_pad_rows(self, md, num_tokens: int) -> int:
        """Rows this rank pads its block with before the MoE round trip: up to the largest
        per-rank token count in the group, so both collectives run in their uniform form.
        Zero without attention DP."""
        counts = self._dp_counts(md, num_tokens)
        return (max(counts) - num_tokens) if counts else 0


def _tp_sums(core: Step5PreviewModelingV2) -> tuple[Callable, Callable]:
    """The bf16 and fp32 completions of attention-TP partial sums, chosen once.

    Under attention TP the o_proj and dense-MLP outputs are bf16 partials, summed by a
    plain allreduce on the IPC workspace (or MNNVL two-shot workspace across GB300 trays);
    a MoE layer's routed + shared partials are fp32 and summed under NCCL (or MNNVL across
    trays). Under attention DP each rank's sums are already whole."""
    if core.dims.attn_tp == 1:

        def whole(x: torch.Tensor) -> torch.Tensor:
            return x

        return whole, whole

    mapping = core.model_config.mapping
    if mapping.is_multi_node():
        max_mnnvl_rows = max(2048, int(core.model_config.max_num_tokens or 8192))
        mnnvl_ws = mnnvl_workspace_args(
            mapping, max_rows=max_mnnvl_rows, hidden=core.dims.hidden, dtype=core.dims.dtype
        )

        def sum_bf16_mnnvl(x: torch.Tensor) -> torch.Tensor:
            return collectives.mnnvl_sum(x, max_mnnvl_rows, **mnnvl_ws)

        def sum_fp32_mnnvl(x: torch.Tensor) -> torch.Tensor:
            return sum_bf16_mnnvl(x.to(core.dims.dtype)).float()

        return sum_bf16_mnnvl, sum_fp32_mnnvl

    bf16_group = allreduce_group_args(mapping)
    fp32_group = allreduce_group_args(mapping, _AR_NCCL)

    def sum_bf16(x: torch.Tensor) -> torch.Tensor:
        return allreduce(
            x,
            None,
            None,
            None,
            None,
            op=_AR_NONE,
            eps=core.eps,
            trigger_completion_at_end=False,
            **bf16_group,
        )

    def sum_fp32(x: torch.Tensor) -> torch.Tensor:
        return allreduce(
            x,
            None,
            None,
            None,
            None,
            op=_AR_NONE,
            eps=core.eps,
            trigger_completion_at_end=False,
            **fp32_group,
        )

    return sum_bf16, sum_fp32


# ------------------------------------------------------------------ layer blocks --


def _project_qkv_and_index(
    core: Step5PreviewModelingV2,
    L: _Layer,
    x: torch.Tensor,
    qkv: torch.Tensor,
    positions: torch.Tensor,
    *,
    fuse_idx: bool,
    paged_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[
    torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None, bool
]:
    """Fused QKV+gate (and sparse indexer `[q | k | z | w]`) projection + fused Triton QK-norm,
    NeoX RoPE, and 192->256 head pad into `qkv`.

    Returns `(gate_logits, idx_tensors, kv_stored)` where `idx_tensors` is `(q, k, z, w)` on sparse layers
    and `None` on sliding layers. When `kv_stored` is true, only the Q rows are in scratch.
    """
    d = core.dims
    hd = d.head_dim
    h, hkv = d.heads, d.kv_heads
    qw, kw = h * hd, hkv * hd
    write_pad_zero = L.index == 0

    if L.sliding:
        proj_qkvg = step5_bf16_mm(x, L.qkvg)
        proj_idx = None
    elif fuse_idx and L.qkvg_idx is not None:
        proj = step5_bf16_mm(x, L.qkvg_idx)
        proj_qkvg = proj[:, : L.n_qkvg]
        proj_idx = proj[:, L.n_qkvg :]
    else:
        proj_qkvg = step5_bf16_mm(x, L.qkvg)
        proj_idx = step5_bf16_mm(x, L.idx)

    kv_stored = triton_qkv_qk_norm_rope_pad(
        proj_qkvg,
        L.q_norm,
        L.k_norm,
        core._rope[L.rope_key],
        positions,
        qkv,
        h,
        hkv,
        core.eps,
        write_pad_zero=write_pad_zero,
        paged_kv=paged_kv,
    )
    gate_logits = proj_qkvg[:, qw + 2 * kw :]

    if proj_idx is None:
        return gate_logits, None, kv_stored

    idx_tensors = triton_index_qk_norm_rope_weights(
        proj_idx,
        L.idx_qn,
        L.idx_kn_w,
        L.idx_kn_b,
        core._rope[L.idx_rope_key],
        positions,
        d.idx_heads,
        core.idx_weight_scale,
        core.eps,
    )
    return gate_logits, idx_tensors, kv_stored


def _tp4_prefill_ar_rmsnorm(
    core: Step5PreviewModelingV2,
    inp: torch.Tensor,
    residual: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    shared: torch.Tensor | None = None,
) -> torch.Tensor:
    """TP4 prefill Lamport AR+RMSNorm supporting arbitrary `rows >= 4` with zero full-tensor copy."""
    prefill_ipc = core._prefill_ipc
    assert prefill_ipc is not None
    rows = inp.shape[0]
    aligned = rows & ~3
    if aligned == rows:
        return collectives.tp_norm(
            prefill_ipc, inp, residual, norm_w, core.eps, shared=shared, algo=core._prefill_tp4_algo
        )[0]
    out = torch.empty((rows, inp.shape[1]), dtype=torch.bfloat16, device=inp.device)
    collectives.tp_norm(
        prefill_ipc,
        inp[:aligned],
        residual[:aligned],
        norm_w,
        core.eps,
        shared=shared[:aligned] if shared is not None else None,
        algo=core._prefill_tp4_algo,
        out=out[:aligned],
    )
    nvlink = core._nvlink
    if nvlink is not None and nvlink.mode == "tp4":
        tail = collectives.tp_norm(
            nvlink,
            inp[aligned:],
            residual[aligned:],
            norm_w,
            core.eps,
            shared=shared[aligned:] if shared is not None else None,
            fp32_wire=shared is not None,
            lamport=shared is not None and core._use_tp4_lamport_moe,
        )[0]
        out[aligned:].copy_(tail)
        return out
    tail_in = (
        core._sum_fp32(inp[aligned:].float() + shared[aligned:].float())
        if shared is not None
        else core._sum_bf16(inp[aligned:])
    )
    triton_add_zero_centred_rmsnorm(
        tail_in, residual[aligned:], norm_w, core.eps, out=out[aligned:]
    )
    return out


def _post_attn_norm(
    core: Step5PreviewModelingV2,
    L: _Layer,
    o_in: torch.Tensor,
    residual: torch.Tensor,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """`o_proj`, TP completion (if any), fp32 `residual += o`, and `norm2` -> `(bf16, prequant)`.

    Under TP4 (`rows <= 512`, `hidden == 4096`), fuses BF16-wire Lamport AllReduce (2x lower
    NVLink traffic than FP32 AR) + FP32 residual + RMSNorm + (for NVFP4 MoE layers) bit-exact
    NVFP4 quantization in a single SM103 CuTe kernel launch, eliminating standalone `fp4_quantize`.
    """
    rows = o_in.shape[0]
    push = core._oproj_push
    if (
        push is not None
        and collectives.oproj_push.supports(push, o_in)
        and L.router is not None
        and L.gs_in is not None
        and L.tg_meta is not None
    ):
        x, xq, xsf = collectives.oproj_push(push, o_in, L.o, residual, L.norm2, core.eps, L.gs_in)
        return x, (xq, xsf)
    runtime, zc_out = collectives.tp_norm.for_projection(
        rows, core.dims.hidden, core.dp_size, core._mnnvl_ar, core._nvlink, core._nvls_prefill
    )
    o_partial = step5_bf16_mm(o_in, L.o, out=zc_out)
    if runtime is not None:
        want_fp4 = core.dp_size == 1 and L.router is not None and L.gs_in is not None
        x, xq, xsf = collectives.tp_norm(
            runtime,
            o_partial,
            residual,
            L.norm2,
            core.eps,
            scale=L.gs_in if want_fp4 else None,
            swizzled=L.tg_meta is None,
        )
        return x, ((xq, xsf) if want_fp4 else None)
    prefill_ipc = core._prefill_ipc
    if (
        prefill_ipc is not None
        and prefill_ipc.mode == "tp4"
        and core.dims.hidden == 4096
        and rows > _NVLINK_MAX_TP4_BF16_ROWS
    ):
        return _tp4_prefill_ar_rmsnorm(core, o_partial, residual, L.norm2), None
    o = core._sum_bf16(o_partial)
    return triton_add_zero_centred_rmsnorm(o, residual, L.norm2, core.eps), None


def _final_norm(core, residual: torch.Tensor) -> torch.Tensor:
    """The final norm reads the residual rounded to bf16 (the reference's `norm_input`)."""
    return cuda_tile_rms_norm(
        residual.to(core.dims.dtype),
        core.w["final_norm"],
        core.eps,
        _NORM_PERSISTENT,
        _NORM_GATHER,
        _ZERO_CENTRED,
    )


def _swiglu_mlp(x, gate_up, down, limit: float, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """A clamped SwiGLU MLP over this rank's intermediate slice: a partial sum under
    attention TP."""
    return step5_bf16_mm(clamped_swiglu(step5_bf16_mm(x, gate_up), limit), down, out=out)


def _dense_mlp_and_norm(
    core: Step5PreviewModelingV2,
    L: _Layer,
    x: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor | None:
    """Dense SwiGLU MLP + TP completion + residual add + next-layer norm (if not last layer)."""
    rows = x.shape[0]
    runtime, zc_out = None, None
    if L.norm_next is not None:
        runtime, zc_out = collectives.tp_norm.for_projection(
            rows, core.dims.hidden, core.dp_size, core._mnnvl_ar, core._nvlink, core._nvls_prefill
        )
    mlp_partial = _swiglu_mlp(x, L.gu, L.dn, L.limit, out=zc_out)
    if runtime is not None and L.norm_next is not None:
        return collectives.tp_norm(runtime, mlp_partial, residual, L.norm_next, core.eps)[0]
    prefill_ipc = core._prefill_ipc
    if (
        L.norm_next is not None
        and prefill_ipc is not None
        and prefill_ipc.mode == "tp4"
        and core.dims.hidden == 4096
        and rows > _NVLINK_MAX_TP4_BF16_ROWS
    ):
        return _tp4_prefill_ar_rmsnorm(core, mlp_partial, residual, L.norm_next)
    mlp = core._sum_bf16(mlp_partial)
    if L.norm_next is None:
        residual.add_(mlp.float())
        return None
    return triton_add_zero_centred_rmsnorm(mlp, residual, L.norm_next, core.eps)


def _experts_tg_prerouted(
    core: Step5PreviewModelingV2,
    L: _Layer,
    xq: torch.Tensor,
    xsf: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run trtllm-gen NVFP4 MoE on pre-quantized `(xq, xsf)` and pre-routed `(ids, weights)`,
    chunked at `_MOE_MAX_T`. Outside tuning, eligible small decode batches can use
    tile-8 expert kernels. Other shapes use the cached runner when available."""
    d = core.dims
    total = xq.shape[0]
    xsf_2d = xsf.reshape(total, -1)
    is_tuning = AutoTuner.get().is_tuning_mode
    if is_tuning and core._tg_moe_tactic_cache:
        core._tg_moe_tactic_cache.clear()

    def _run_chunk(
        xq_c: torch.Tensor,
        xsf_c: torch.Tensor,
        ids_c: torch.Tensor,
        wts_c: torch.Tensor,
        out_c: torch.Tensor | None,
    ) -> torch.Tensor:
        return nvfp4_experts(
            xq_c,
            xsf_c,
            ids_c,
            wts_c,
            L.tg_w1,
            L.tg_s1,
            L.tg_w2,
            L.tg_s2,
            L.tg_meta,
            offset=d.expert_offset,
            num_experts=d.num_experts,
            top_k=core.topk,
            intermediate=d.moe_inter,
            local=d.local_experts,
            runner=core._tg_moe_runner,
            decode_runner=core._tg_moe_runner_decode,
            tactics=core._tg_moe_tactic_cache,
            fastpath=core._use_moe_fastpath and not is_tuning,
            lowm_rows=core._sm103_moe_rows,
            use_tables=core._use_tile8_tables,
            use_pdl=core._moe_pdl,
            tune_max_num_tokens=core.tune_max_num_tokens,
            out=out_c,
        )

    if total <= _MOE_MAX_T:
        return _run_chunk(xq, xsf_2d, ids, weights, out)
    parts = []
    for start in range(0, total, _MOE_MAX_T):
        stop = min(start + _MOE_MAX_T, total)
        out_slice = None if out is None else out[start:stop]
        parts.append(
            _run_chunk(
                xq[start:stop], xsf_2d[start:stop], ids[start:stop], weights[start:stop], out_slice
            )
        )
    return out if out is not None else torch.cat(parts, 0)


def _route_tokens(
    core: Step5PreviewModelingV2,
    L: _Layer,
    x: torch.Tensor,
    *,
    out_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute routing weights and IDs with the fused decode router or cuBLAS logits."""
    return route_experts(
        x,
        L.router,
        L.router_nk,
        L.router_bias,
        core.topk,
        core.routed_scale,
        core._router_cute,
        out_bf16,
    )


def _experts(
    core,
    L: _Layer,
    x: torch.Tensor,
    prequant: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Route, quantize and run this rank's experts -- its EP window at its moe_tp slice of
    the intermediate -- over `x`, at most `_MOE_MAX_T` rows a call. bf16 partial sum."""
    d = core.dims
    tg_meta = getattr(L, "tg_meta", None)
    chunks = torch.split(x, _MOE_MAX_T, 0)
    use_prequant = prequant is not None and len(chunks) == 1
    parts = []
    for chunk in chunks:
        weights, ids = _route_tokens(core, L, chunk, out_bf16=(tg_meta is not None))
        if tg_meta is not None:
            if use_prequant:
                xq, xsf = prequant
            else:
                xq, xsf = fp4_quantize(chunk.contiguous(), L.gs_in, _SF_VEC, False, False)
            parts.append(_experts_tg_prerouted(core, L, xq, xsf, ids, weights))
            continue
        if getattr(L, "bf16_cute", False):
            ws = core._bf16_moe_ws
            if ws is None or chunk.shape[0] > ws.max_tokens:
                ws = Step5Bf16MoeWorkspace(
                    chunk.shape[0], d.hidden, d.moe_inter, core.topk, d.local_experts, chunk.device
                )
            parts.append(
                bf16_experts(
                    chunk.contiguous(),
                    ids,
                    weights,
                    L.fc1,
                    L.fc2,
                    local_start=d.expert_offset,
                    swiglu_limit=L.expert_limit_scalar,
                    workspace=ws,
                    use_pdl=core._moe_pdl,
                )
            )
            continue
        if L.gs_in is not None:
            if use_prequant:
                xq, xsf = prequant
            else:
                xq, xsf = fp4_quantize(chunk, L.gs_in, _SF_VEC, False, _SF_SWIZZLED)
            moe_in, moe_kw = xq, dict(input_sf=xsf, swizzled_input_sf=_SF_SWIZZLED)
        else:
            moe_in, moe_kw = chunk, {}
        parts.append(
            fused_moe(
                moe_in,
                ids,
                weights,
                L.fc1,
                None,
                L.fc2,
                None,
                chunk.dtype,
                L.quant_scales,
                swiglu_limit=L.expert_limits,
                tp_size=d.moe_tp,
                tp_rank=d.moe_tp_rank,
                ep_size=d.moe_ep,
                ep_rank=d.moe_ep_rank,
                use_fused_finalize=core.moe_fused_finalize,
                activation_type=_FUSED_MOE_ACT_SWIGLU,
                swiglu_clamp_after_silu=True,
                **moe_kw,
            )[0]
        )
    return parts[0] if len(parts) == 1 else torch.cat(parts, 0)


def _moe_alltoall_nvfp4(
    core: Step5PreviewModelingV2,
    L: _Layer,
    x: torch.Tensor,
    counts: tuple[int, ...],
) -> torch.Tensor:
    """Wide-EP NVFP4 routed MoE over MNNVL `NVLinkOneSided` sentinel All-to-All."""
    d = core.dims
    a2a = core._moe_a2a_nvfp4
    assert a2a is not None
    cap = a2a.max_num_tokens_per_rank
    rounds = alltoall_rounds(counts, cap)
    outs = []
    for r, sizes in enumerate(rounds):
        chunk = x[r * cap : r * cap + sizes[core.rank]]
        if not max(sizes):
            outs.append(chunk)
            continue
        if chunk.shape[0]:
            weights, ids = _route_tokens(core, L, chunk, out_bf16=True)
            xq, xsf = fp4_quantize(chunk.contiguous(), L.gs_in, _SF_VEC, False, False)
            xsf = xsf.view(chunk.shape[0], -1)
        else:
            weights = chunk.new_empty((0, core.topk), dtype=torch.bfloat16)
            ids = chunk.new_empty((0, core.topk), dtype=torch.int32)
            xq = chunk.new_empty((0, d.hidden // 2), dtype=torch.uint8)
            xsf = chunk.new_empty((0, d.hidden // _SF_VEC), dtype=torch.uint8)
        rq, rsf, rids, rw = moe_alltoall_dispatch(a2a, xq, xsf, ids, weights, sizes)
        comb_rows = moe_alltoall_combine_rows(a2a, max(sizes), d.hidden)
        _experts_tg_prerouted(core, L, rq, rsf, rids, rw, out=comb_rows)
        outs.append(moe_alltoall_combine(a2a, comb_rows))
    return outs[0] if len(outs) == 1 else torch.cat(outs, 0)


def _moe_alltoall_bf16(
    core: Step5PreviewModelingV2,
    L: _Layer,
    x: torch.Tensor,
    counts: tuple[int, ...],
) -> torch.Tensor:
    """Wide-EP BF16 routed MoE (Layers 88-90) over MNNVL `NVLinkOneSided` All-to-All."""
    d = core.dims
    a2a = core._moe_a2a_bf16
    assert a2a is not None
    cap = a2a.max_num_tokens_per_rank
    rounds = alltoall_rounds(counts, cap)
    outs = []
    for r, sizes in enumerate(rounds):
        chunk = x[r * cap : r * cap + sizes[core.rank]]
        if not max(sizes):
            outs.append(chunk)
            continue
        if chunk.shape[0]:
            weights, ids = _route_tokens(core, L, chunk, out_bf16=False)
        else:
            weights = chunk.new_empty((0, core.topk), dtype=torch.float32)
            ids = chunk.new_empty((0, core.topk), dtype=torch.int32)
        rx, _, rids, rw = moe_alltoall_dispatch(a2a, chunk.contiguous(), None, ids, weights, sizes)
        ws = core._bf16_moe_ws
        if ws is None or rx.shape[0] > ws.max_tokens:
            ws = Step5Bf16MoeWorkspace(
                rx.shape[0], d.hidden, d.moe_inter, core.topk, d.local_experts, rx.device
            )
            core._bf16_moe_ws = ws
        experts_out = bf16_experts(
            rx.contiguous(),
            rids,
            rw,
            L.fc1,
            L.fc2,
            local_start=d.expert_offset,
            swiglu_limit=L.expert_limit_scalar,
            workspace=ws,
            use_pdl=core._moe_pdl,
        )
        outs.append(moe_alltoall_combine(a2a, experts_out))
    return outs[0] if len(outs) == 1 else torch.cat(outs, 0)


def _moe_and_norm(
    core: Step5PreviewModelingV2,
    L: _Layer,
    x: torch.Tensor,
    residual: torch.Tensor,
    pad_rows: int,
    prequant: tuple[torch.Tensor, torch.Tensor] | None = None,
    cur_stream: torch.cuda.Stream | None = None,
    dp_counts: tuple[int, ...] = (),
) -> torch.Tensor | None:
    """MoE (routed + side-stream-overlapped shared expert) + collective completion + fp32
    residual add + next-layer RMSNorm -> bf16."""
    rows = x.shape[0]
    nvlink = core._nvlink
    side = core._side_stream

    # Launch the shared expert on a default-priority side stream so it overlaps routed MoE
    # and inter-GPU collectives (CUDA-graph safe fork/join events).
    if side is not None and x.is_cuda:
        cur = cur_stream if cur_stream is not None else torch.cuda.current_stream(x.device)
        x.record_stream(side)
        core._side_fork.record(cur)
        side.wait_event(core._side_fork)
        with torch.cuda.stream(side):
            shared = _swiglu_mlp(x, L.sgu, L.sdn, L.shared_limit)
        core._side_join.record(side)
        shared.record_stream(cur)
    else:
        cur = None
        shared = _swiglu_mlp(x, L.sgu, L.sdn, L.shared_limit)

    if core.dp_size == 1:
        routed = _experts(core, L, x, prequant=prequant)
        if cur is not None:
            cur.wait_event(core._side_join)
        if L.norm_next is not None:
            runtime = collectives.tp_norm.for_moe(
                rows, core.dims.hidden, core._mnnvl_ar, nvlink, core._nvls_prefill
            )
            if runtime is not None:
                return collectives.tp_norm(
                    runtime,
                    routed,
                    residual,
                    L.norm_next,
                    core.eps,
                    shared=shared,
                    fp32_wire=runtime is nvlink,
                    lamport=runtime is nvlink and core._use_tp4_lamport_moe,
                )[0]
        prefill_ipc = core._prefill_ipc
        if (
            L.norm_next is not None
            and prefill_ipc is not None
            and prefill_ipc.mode == "tp4"
            and core.dims.hidden == 4096
            and rows > _NVLINK_MAX_DECODE_ROWS
        ):
            return _tp4_prefill_ar_rmsnorm(core, routed, residual, L.norm_next, shared=shared)
        mlp = core._sum_fp32(routed.float() + shared.float())
        if L.norm_next is None:
            residual.add_(mlp)
            return None
        return triton_add_zero_centred_rmsnorm(mlp, residual, L.norm_next, core.eps)

    d = core.dims
    # On DEP4, Lamport packed AG/RS beats A2A at decode (<= _NVLINK_MAX_DECODE_ROWS),
    # whereas NVLinkOneSided A2A eliminates the 48ms RS + 52ms AG at prefill (> 256).
    use_a2a_now = bool(dp_counts) and (
        core.dp_size >= 8 or max(dp_counts) > _NVLINK_MAX_DECODE_ROWS
    )
    if use_a2a_now and core._moe_a2a_nvfp4 is not None and L.tg_meta is not None:
        routed = _moe_alltoall_nvfp4(core, L, x, dp_counts)
        if cur is not None:
            cur.wait_event(core._side_join)
        if L.norm_next is None:
            residual.add_(routed.float() + shared.float())
            return None
        return triton_add_zero_centred_rmsnorm(
            routed, residual, L.norm_next, core.eps, shared=shared
        )
    if use_a2a_now and core._moe_a2a_bf16 is not None and getattr(L, "bf16_cute", False):
        routed = _moe_alltoall_bf16(core, L, x, dp_counts)
        if cur is not None:
            cur.wait_event(core._side_join)
        if L.norm_next is None:
            residual.add_(routed.float() + shared.float())
            return None
        return triton_add_zero_centred_rmsnorm(
            routed, residual, L.norm_next, core.eps, shared=shared
        )

    local_rows = rows + pad_rows
    x_pad = x if not pad_rows else nn.functional.pad(x, [0, 0, 0, pad_rows])
    group, pg = core.dp_group, core.dp_process_group

    if L.tg_meta is not None and local_rows <= _MOE_MAX_T and d.hidden == 4096 and core.topk == 8:
        # Local route + linear NVFP4 quantize on `local_rows` only, then 2,368 B/tok packed AG
        # (3.46x smaller than 8,192 B/tok BF16 AG, and 1/world router/quantize work).
        weights, ids = _route_tokens(core, L, x_pad, out_bf16=False)
        if (
            nvlink is not None
            and nvlink.mode == "dep4"
            and 1 <= local_rows <= _NVLINK_MAX_DECODE_ROWS
        ):
            g_xq, g_xsf, g_ids, g_wts = collectives.dep_gather(
                nvlink, x_pad.contiguous(), L.gs_in, ids, weights
            )
        else:
            xq, xsf = fp4_quantize(x_pad.contiguous(), L.gs_in, _SF_VEC, False, False)
            packed = triton_pack_dep_fp4_tokens(xq, xsf, ids, weights)
            g_packed = allgather(packed.view(torch.bfloat16), None, group, pg).view(torch.int32)
            g_xq, g_xsf, g_ids, g_wts = triton_unpack_dep_fp4_tokens(g_packed)
        experts_bf16 = _experts_tg_prerouted(core, L, g_xq, g_xsf, g_ids, g_wts)
    else:
        gathered = allgather(x_pad, None, group, pg)
        experts_bf16 = _experts(core, L, gathered)

    if cur is not None:
        cur.wait_event(core._side_join)

    if L.norm_next is not None:
        dep_runtime = collectives.dep_norm.for_shard(
            local_rows, d.hidden, nvlink, core._nvls_prefill, core._prefill_ipc
        )
        if dep_runtime is not None:
            return collectives.dep_norm(
                dep_runtime,
                experts_bf16,
                shared,
                residual,
                L.norm_next,
                core.eps,
                local_rows=local_rows,
                valid_rows=rows,
            )

    routed = reducescatter(experts_bf16.float(), None, group, pg)
    routed_valid = routed if not pad_rows else routed[:rows]
    if L.norm_next is None:
        residual.add_(routed_valid + shared.float())
        return None
    return triton_add_zero_centred_rmsnorm(
        routed_valid, residual, L.norm_next, core.eps, shared=shared
    )


def _store_kv(
    core: Step5PreviewModelingV2,
    kv: tuple[torch.Tensor, torch.Tensor],
    qkv: torch.Tensor,
    req: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
) -> None:
    """Append BF16 K/V heads using the physical width of this layer's pages."""
    d = core.dims
    rows = qkv.shape[0]
    heads = qkv.view(rows, d.heads + 2 * d.kv_heads, core.pad_dim)
    width = kv[0].size(-1)
    if width != core.pad_dim:
        # Preserve the packed QKV row and head strides while omitting the padding.
        heads = heads[..., :width]
    k = heads[:, d.heads : d.heads + d.kv_heads]
    v = heads[:, d.heads + d.kv_heads :]
    b = core._bound
    assert b is not None
    qsa_paged_kv_store(k, v, kv[0], kv[1], req, positions, table, b.tokens_per_block)


def _decode_pages(table: torch.Tensor, columns: torch.Tensor) -> torch.Tensor:
    """Resolve [sequence, verify position] columns once for all layers sharing a pool."""
    pages = table.gather(1, columns.clamp(0, table.size(1) - 1))
    return torch.where((columns >= 0) & (columns < table.size(1)), pages, -1).flatten()


def _slot_table(core, md, rows: int) -> torch.Tensor:
    """`[rows, blocks]` int32 slot ids of each request's full-attention blocks, from the
    engine's device block offsets; `-1` past each request's allocated blocks (columns the
    engine did not stage this step)."""
    b = core._bound
    offsets = md.kv_cache_block_offsets[b.slot_pool, :rows, 0]
    table = torch.div(offsets, b.slot_scale, rounding_mode="floor")
    blocks = torch.div(
        md.kv_lens_cuda_runtime[:rows] + (b.tokens_per_block - 1),
        b.tokens_per_block,
        rounding_mode="floor",
    )
    cols = torch.arange(table.shape[1], device=table.device, dtype=blocks.dtype)
    return torch.where(cols[None, :] < blocks[:, None], table, -1).to(torch.int32).contiguous()


def _kz_slot_table(core, md, rows: int, full_table: torch.Tensor) -> torch.Tensor:
    """`[rows, blocks]` int32 slot ids of each request's `[k | z]` blocks.

    Zero-cost identity in 2-pool mode; converts the dedicated sliding-window `kz` pool
    block offsets in 3-pool compact mode (CUDA-graph safe)."""
    b = core._bound
    if b.kz_pool == b.slot_pool and b.kz_scale == b.slot_scale:
        return full_table
    offsets = md.kv_cache_block_offsets[b.kz_pool, :rows, 0]
    kz_tbl = torch.div(offsets, b.kz_scale, rounding_mode="floor")
    return torch.where(full_table >= 0, kz_tbl, -1).to(torch.int32).contiguous()


def _swa_slot_table(core, md, rows: int) -> torch.Tensor | None:
    """`[rows, blocks]` int32 slot ids of each request's sliding-window blocks (`-1` for
    unallocated or evicted scratch-reused blocks; CUDA-graph safe)."""
    b = core._bound
    if b.swa_pool is None or b.swa_scale is None:
        return None
    k_off = md.kv_cache_block_offsets[b.swa_pool, :rows, 0]
    v_off = md.kv_cache_block_offsets[b.swa_pool, :rows, 1]
    s_blocks = torch.div(
        md.kv_lens_cuda_runtime[:rows] + (b.tokens_per_block - 1),
        b.tokens_per_block,
        rounding_mode="floor",
    )
    s_cols = torch.arange(k_off.shape[1], device=k_off.device, dtype=s_blocks.dtype)
    valid = (s_cols[None, :] < s_blocks[:, None]) & (v_off != k_off)
    return (
        torch.where(valid, torch.div(k_off, b.swa_scale, rounding_mode="floor"), -1)
        .to(torch.int32)
        .contiguous()
    )


def _step_args(md: TrtllmAttentionMetadata) -> dict:
    """The batch state every sliding-layer attention call of one step shares."""
    return dict(
        sequence_length=md.kv_lens_cuda_runtime,
        host_past_key_value_lengths=md.kv_lens_runtime,
        host_total_kv_lens=md.host_total_kv_lens,
        context_lengths=md.prompt_lens_cuda_runtime,
        host_context_lengths=md.prompt_lens_cpu_runtime,
        host_request_types=md.host_request_types_runtime,
        kv_cache_block_offsets=md.kv_cache_block_offsets,
        host_kv_cache_pool_pointers=md.host_kv_cache_pool_pointers,
        host_kv_cache_pool_mapping=md.host_kv_cache_pool_mapping,
        workspace=md.effective_workspace,
        tokens_per_block=md.tokens_per_block,
        max_num_requests=md.max_num_requests,
        max_context_length=md.max_context_length,
        max_seq_len=md.max_seq_len,
        trtllm_gen_jit_warmup=md.trtllm_gen_jit_warmup,
        use_paged_context_fmha=md.use_paged_context_fmha,
        beam_width=md.effective_beam_width,
        cache_indirection=md.cache_indirection,
        block_ids_per_seq=md.block_ids_per_seq,
        max_context_q_len_override=md.max_context_q_len_override,
        is_cross=md.is_cross,
        is_spec_decoding_enabled=md.is_spec_decoding_enabled,
        use_spec_decoding=md.use_spec_decoding,
        is_spec_dec_tree=md.is_spec_dec_tree,
        spec_decoding_generation_lengths=md.spec_decoding_generation_lengths,
        spec_decoding_position_offsets=md.spec_decoding_position_offsets_for_cpp,
        spec_decoding_packed_mask=md.spec_decoding_packed_mask,
        spec_decoding_bl_tree_mask_offset=md.spec_decoding_bl_tree_mask_offset,
        spec_decoding_bl_tree_mask=md.spec_decoding_bl_tree_mask,
        spec_decoding_target_max_draft_tokens=md.max_total_draft_tokens,
        spec_bl_tree_first_sparse_mask_offset_kv=md.spec_bl_tree_first_sparse_mask_offset_kv,
        num_sparse_topk=md.num_sparse_topk,
        flash_mla_tile_scheduler_metadata=md.flash_mla_tile_scheduler_metadata,
        flash_mla_num_splits=md.flash_mla_num_splits,
        max_num_sequences=md.max_num_sequences,
        force_prepare_spec_dec_tree_mask=md.force_prepare_spec_dec_tree_mask,
    )


class _PrefillPlan(NamedTuple):
    """The host-derived index state of one prefill step, shared by every sparse layer.

    `req` the batch row of every token; `table` the slot table; `kz_slot` / `kz_off`
    where each token's `[k | z]` row goes; `comp_slot` / `comp_off` `[R, 8]` where the
    tokens of each region this step completes sit, `sum_slot` / `sum_reg` where its
    summary goes (R may be 0); `ctx` per context request `(request, first row, rows, columns)`
    with columns = its last position // 8; `gen` the first generation row (the step's last
    rows, one per generation request)."""

    req: torch.Tensor
    table: torch.Tensor
    kz_slot: torch.Tensor
    kz_off: torch.Tensor
    comp_slot: torch.Tensor | None
    comp_off: torch.Tensor | None
    sum_slot: torch.Tensor | None
    sum_reg: torch.Tensor | None
    ctx: list
    ctx_past: list
    ctx_tables: list[torch.Tensor]
    gen: int
    gen_columns: int
    swa_table: torch.Tensor | None


class _PieceSite(device_copy.CopySiteEnum):
    RESIDUAL = ("step5.piece.residual", device_copy.Direction.D2D)
    ATTENTION = ("step5.piece.attention", device_copy.Direction.D2D)
    OUTPUT = ("step5.piece.output", device_copy.Direction.D2D)
    RESIDUAL_PAD = ("step5.piece.residual_pad", device_copy.Direction.FILL)
    ATTENTION_PAD = ("step5.piece.attention_pad", device_copy.Direction.FILL)


class _PrefillPiece:
    """Capture the token-local section between attention and the next QKV projection.

    A target owns one pool per row bucket. Its layers always replay in order on one stream.
    Only the three buffers outside the pool can hold values across a graph boundary.
    """

    def __init__(self, rows: int, core: Step5PreviewModelingV2, stream: torch.cuda.Stream) -> None:
        d = core.dims
        self.stream = stream
        self.pool = torch.cuda.graph_pool_handle()
        self.residual = torch.empty((rows, d.hidden), dtype=torch.float32, device=stream.device)
        self.attention = torch.empty(
            (rows, d.heads * d.head_dim), dtype=d.dtype, device=stream.device
        )
        self.output = torch.empty((rows, d.hidden), dtype=d.dtype, device=stream.device)
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.warmed: set[int] = set()

    def begin(self, h: torch.Tensor) -> torch.Tensor:
        """Initialize the fp32 residual from the current [tokens, hidden] embedding."""
        rows = h.shape[0]
        residual = self.residual[:rows]
        device_copy.copy(_PieceSite.RESIDUAL, residual, h)
        device_copy.fill_tail(_PieceSite.RESIDUAL_PAD, self.residual, rows, 0)
        device_copy.fill_tail(_PieceSite.ATTENTION_PAD, self.attention, rows, 0)
        return residual

    def _run(self, core: Step5PreviewModelingV2, layer: _Layer) -> None:
        x, prequant = _post_attn_norm(core, layer, self.attention, self.residual)
        out = _moe_and_norm(
            core, layer, x, self.residual, 0, prequant=prequant, cur_stream=self.stream
        )
        assert out is not None
        device_copy.copy(_PieceSite.OUTPUT, self.output, out)

    def apply(
        self, core: Step5PreviewModelingV2, layer: _Layer, attention: torch.Tensor
    ) -> torch.Tensor:
        """Return a temporary [tokens, hidden] view for the next eager projection."""
        rows = attention.shape[0]
        device_copy.copy(_PieceSite.ATTENTION, self.attention[:rows], attention)
        graph = self.graphs.get(layer.index)
        if graph is None:
            if layer.index not in self.warmed:
                self._run(core, layer)
                self.warmed.add(layer.index)
                return self.output[:rows]
            # Capture on the warmed execution stream. Avoid a global synchronization per layer.
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=self.pool, capture_error_mode="thread_local")
            try:
                self._run(core, layer)
            finally:
                graph.capture_end()
            self.graphs[layer.index] = graph
        graph.replay()
        return self.output[:rows]


class PrefillTarget:
    """The general case: context rows, and possibly generation rows beside them."""

    def __init__(self, core: Step5PreviewModelingV2) -> None:
        """Take the per-layer weight views this target's forward reads, once."""
        self.core = core
        # Off unless TRTLLM_MODELING_V2_VALIDATE asks for it; each target owns its flag.
        self._contract_pending = step_contract_enabled()
        self._norm0 = core.w["l0_norm1"]
        self._layers = _layer_views(core)
        self._pieces: dict[int, _PrefillPiece] = {}
        # Off by default. Capture repeated TP4 prefill buckets when the extra graph memory fits.
        self._piecewise = (
            os.environ.get("TRTLLM_STEP5_PIECEWISE_PREFILL") == "1"
            and core.dp_size == 1
            and core.dims.attn_tp == 4
            and core.dims.hidden == 4096
            and core.dims.dtype == torch.bfloat16
            and core._nvls_prefill is not None
        )

    def _piece(self, rows: int, stream: torch.cuda.Stream | None) -> _PrefillPiece | None:
        if (
            not self._piecewise
            or not 512 < rows <= 2048
            or stream is None
            or not stream.cuda_stream
            or torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()
            or is_in_breakable_cuda_graph()
            or AutoTuner.get().is_tuning_mode
        ):
            return None
        bucket = (rows + 511) // 512 * 512
        piece = self._pieces.get(bucket)
        if piece is None:
            piece = self._pieces[bucket] = _PrefillPiece(bucket, self.core, stream)
        return piece if piece.stream == stream else None

    def _check_step_contract(self, md) -> None:
        """Opt-in first-forward fail-fast: calling `step_args` reads every metadata field
        this target consumes, so an upstream rename surfaces here rather than mid-forward."""
        if not self._contract_pending:
            return
        try:
            self.step_args(md)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def step_args(self, md: TrtllmAttentionMetadata, gen_p: int = 1) -> dict:
        """The batch state the sliding-layer attention calls of one step share."""
        step = _step_args(md)
        step["num_contexts"] = md.num_contexts
        step["num_ctx_tokens"] = md.num_ctx_tokens
        step["predicted_tokens_per_seq"] = gen_p
        return step

    def _plan(self, md, positions: torch.Tensor) -> _PrefillPlan:
        """The step's sparse-layer index state, from the host metadata."""
        core = self.core
        b = core._bound
        assert b is not None
        dev = positions.device
        tpb, rpb, region = b.tokens_per_block, b.regions_per_block, core.region
        num_seqs = md.num_seqs
        num_ctx = md.num_contexts
        new = [int(n) for n in md.seq_lens[:num_seqs]]
        total = [int(n) for n in md.kv_lens_runtime[:num_seqs]]
        cached = [t - n for t, n in zip(total, new)]

        req_host = torch.repeat_interleave(
            torch.arange(num_seqs, dtype=torch.int32), torch.tensor(new, dtype=torch.int64)
        )
        req = req_host.to(dev, non_blocking=True)
        table = _slot_table(core, md, num_seqs)
        kz_table = _kz_slot_table(core, md, num_seqs, table)
        pos_l = positions.long()
        kz_slot = kz_table[req.long(), pos_l // tpb].long()
        kz_off = pos_l % tpb

        # The regions this step completes: those whose last token is among its new tokens.
        reg_req, reg_id = [], []
        for j in range(num_seqs):
            first, last = cached[j] // region, total[j] // region
            if last > first:
                reg_req.append(torch.full((last - first,), j, dtype=torch.int64))
                reg_id.append(torch.arange(first, last, dtype=torch.int64))
        comp_slot = comp_off = sum_slot = sum_reg = None
        if reg_req:
            rr = torch.cat(reg_req).to(dev, non_blocking=True)
            ri = torch.cat(reg_id).to(dev, non_blocking=True)
            src = ri[:, None] * region + torch.arange(region, device=dev)
            comp_slot = kz_table[rr[:, None], src // tpb].long()
            comp_off = src % tpb
            sum_slot = table[rr, (ri * region) // tpb].long()
            sum_reg = ri % rpb

        ctx, ctx_past, ctx_tables, row = [], [], [], 0
        for j in range(num_ctx):
            ctx.append((j, row, new[j], (total[j] - 1) // region))
            ctx_past.append(cached[j])
            # Restrict the per-request block table to live pages.
            pages = (total[j] + tpb - 1) // tpb
            ctx_tables.append(table[j, :pages].unsqueeze(0))
            row += new[j]
        swa_table = _swa_slot_table(core, md, num_seqs)
        if num_ctx < num_seqs:
            max_gen_cols = max(((total[j] - 1) // region) + 1 for j in range(num_ctx, num_seqs))
            gen_columns = max(32, ((max_gen_cols + 31) // 32) * 32)
        else:
            gen_columns = 1
        return _PrefillPlan(
            req=req,
            table=table,
            kz_slot=kz_slot,
            kz_off=kz_off,
            comp_slot=comp_slot,
            comp_off=comp_off,
            sum_slot=sum_slot,
            sum_reg=sum_reg,
            ctx=ctx,
            ctx_past=ctx_past,
            ctx_tables=ctx_tables,
            gen=row,
            gen_columns=gen_columns,
            swa_table=swa_table,
        )

    def _sparse_layer(
        self,
        L: _Layer,
        qkv: torch.Tensor,
        gate_logits: torch.Tensor,
        idx_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        plan: _PrefillPlan,
        sel: torch.Tensor,
        gen_sel: torch.Tensor | None,
        region_ids: bool,
        gen_scores_buf: torch.Tensor | None,
    ) -> torch.Tensor:
        """A sparse layer's attention core + fused sigmoid gate over prefill/mixed rows.
        Returns flat `[T, H * 192]` bf16 ready for `o_proj`."""
        core = self.core
        d = core.dims
        b = core._bound
        assert b is not None
        i = L.index
        rows = qkv.shape[0]
        kv = b.kv[i]
        _store_kv(core, kv, qkv, plan.req, positions, plan.table)
        q, k, z, w = idx_tensors
        csa_prefill_store(
            k,
            z,
            b.kz[i],
            b.summary[i],
            plan.kz_slot,
            plan.kz_off,
            plan.comp_slot,
            plan.comp_off,
            plan.sum_slot,
            plan.sum_reg,
        )
        groups = d.kv_heads
        summary = b.summary[i]
        for j, first, count, columns in plan.ctx:
            last = first + count
            csa_select(
                q[first:last],
                w[first:last],
                summary,
                plan.table[j : j + 1],
                plan.req[first:last],
                positions[first:last],
                groups,
                columns,
                out_sel=sel[:, first:last, :],
                deterministic=_TOPK_DETERMINISTIC,
                region_ids=region_ids,
            )
        if gen_sel is not None:
            csa_select(
                q[plan.gen :],
                w[plan.gen :],
                summary,
                plan.table,
                plan.req[plan.gen :],
                positions[plan.gen :],
                groups,
                plan.gen_columns,
                scores_buf=gen_scores_buf,
                out_sel=gen_sel,
                deterministic=_TOPK_DETERMINISTIC,
            )
        q_3d = qkv.view(rows, d.heads + 2 * d.kv_heads, core.pad_dim)[:, : d.heads]
        if plan.gen == rows and len(plan.ctx) == 1:
            return sparse_gqa(
                q=q_3d,
                k_cache=kv[0],
                v_cache=kv[1],
                context=True,
                block_table=plan.ctx_tables[0],
                selected_tokens=sel,
                region_ids=region_ids,
                request_indices=plan.req,
                gate=gate_logits,
                tokens_per_block=b.tokens_per_block,
                softmax_scale=core.softmax_scale,
            )
        # Decode short contexts and generation tokens in a single batch.
        if all(count < 64 for _, _, count, _ in plan.ctx):
            return sparse_gqa(
                q=q_3d,
                k_cache=kv[0],
                v_cache=kv[1],
                block_table=plan.table,
                selected_tokens=sel,
                request_indices=plan.req,
                gate=gate_logits,
                tokens_per_block=b.tokens_per_block,
                softmax_scale=core.softmax_scale,
            )
        o_in = torch.empty((rows, d.heads * d.head_dim), dtype=qkv.dtype, device=qkv.device)
        # Each context uses one block table row. This avoids reading the lone-row count on the host.
        # Both attention kernels use the group stride of the full selection buffer.
        req_zero = (
            plan.req
            if len(plan.ctx) == 1
            else torch.zeros(
                max(count for _, _, count, _ in plan.ctx),
                dtype=plan.req.dtype,
                device=qkv.device,
            )
        )
        for j, first, count, _ in plan.ctx:
            last = first + count
            sparse_gqa(
                q=q_3d[first:last],
                k_cache=kv[0],
                v_cache=kv[1],
                context=True,
                block_table=plan.ctx_tables[j],
                selected_tokens=sel[:, first:last, :],
                region_ids=region_ids,
                request_indices=req_zero[:count],
                gate=gate_logits[first:last],
                tokens_per_block=b.tokens_per_block,
                softmax_scale=core.softmax_scale,
                out=o_in[first:last],
            )
        if gen_sel is not None:
            sparse_gqa(
                q=q_3d[plan.gen :],
                k_cache=kv[0],
                v_cache=kv[1],
                block_table=plan.table,
                selected_tokens=gen_sel,
                request_indices=plan.req[plan.gen :],
                gate=gate_logits[plan.gen :],
                tokens_per_block=b.tokens_per_block,
                softmax_scale=core.softmax_scale,
                out=o_in[plan.gen :],
            )
        return o_in

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        return_pre_norm_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        core = self.core
        md = attn_metadata
        self._check_step_contract(md)
        d = core.dims

        h = (
            nn.functional.embedding(input_ids, core.w["embed"])
            if inputs_embeds is None
            else inputs_embeds
        )
        rows = h.shape[0]
        dev = h.device
        positions = position_ids.view(-1)
        dp_counts = core._dp_counts(md, rows)
        pad_rows = (max(dp_counts) - rows) if dp_counts else 0
        plan = self._plan(md, positions)
        num_gens = md.num_seqs - md.num_contexts
        gen_rows = rows - plan.gen
        gen_p = (gen_rows // num_gens) if (num_gens > 0 and gen_rows > 0) else 1
        step = self.step_args(md, gen_p=gen_p)
        fuse_idx = d.attn_tp == 1 or rows < _FUSED_QKVG_IDX_TP_MAX_ROWS

        # One set of attention scratch for every layer: each is fully rewritten by layer
        # i's producer before its consumer reads it, all on one stream. Layer 0 zeroes
        # the pad lanes of `qkv` in-place via `write_pad_zero=True`.
        qkv = torch.empty(
            rows, (d.heads + 2 * d.kv_heads) * core.pad_dim, dtype=h.dtype, device=dev
        )
        # Rowtile rebuilds a sorted region union. Decode consumes expanded tokens directly,
        # so keep the full selection layout for mixed batches containing short contexts.
        region_ids = (
            d.kv_heads == 1
            and d.heads in (8, 16)
            and core.region == 8
            and core.region_topk == 512
            and plan.gen > 0
            and all(count >= 64 for _, _, count, _ in plan.ctx)
        )
        full_width = core.region * (core.region_topk + 1)
        sel = torch.empty(
            d.kv_heads,
            plan.gen if region_ids else rows,
            core.region + core.region_topk if region_ids else full_width,
            dtype=torch.int32,
            device=dev,
        )
        gen_sel = None
        if plan.gen < rows:
            gen_sel = (
                torch.empty(d.kv_heads, gen_rows, full_width, dtype=torch.int32, device=dev)
                if region_ids
                else sel[:, plan.gen :, :]
            )
        gen_scores_buf = (
            torch.empty(
                d.kv_heads * (rows - plan.gen),
                plan.gen_columns,
                dtype=torch.float32,
                device=dev,
            )
            if plan.gen < rows
            else None
        )

        b = core._bound
        assert b is not None
        use_cute_swa = (
            (plan.gen == rows or core._use_swa_decode_cute)
            and plan.swa_table is not None
            and swa_prefill.supports(dev, d.head_dim, d.heads, d.kv_heads, rows)
        )
        attn: torch.Tensor | None = (
            None
            if use_cute_swa
            else torch.empty(rows, d.heads * core.pad_dim, dtype=h.dtype, device=dev)
        )
        o_in_swa: torch.Tensor | None = (
            torch.empty(rows, d.heads * d.head_dim, dtype=d.dtype, device=dev)
            if use_cute_swa
            else None
        )
        swa_k_buf: torch.Tensor | None = None
        swa_v_buf: torch.Tensor | None = None
        if use_cute_swa and any(past > 0 for past in plan.ctx_past):
            max_kv = max(
                min(past, core.window - 1) + n
                for (_, _, n, _), past in zip(plan.ctx, plan.ctx_past)
                if past > 0
            )
            swa_k_buf = torch.empty((max_kv, d.kv_heads, d.head_dim), dtype=d.dtype, device=dev)
            swa_v_buf = torch.empty((max_kv, d.kv_heads, d.head_dim), dtype=d.dtype, device=dev)
        cur_stream = torch.cuda.current_stream(dev) if dev.type == "cuda" else None

        piece = self._piece(rows, cur_stream)
        residual = h.float() if piece is None else piece.begin(h)
        x = cuda_tile_rms_norm(
            residual, self._norm0, core.eps, _NORM_PERSISTENT, _NORM_GATHER, _ZERO_CENTRED
        ).to(d.dtype)
        for L in self._layers:
            gate_logits, idx_tensors, _ = _project_qkv_and_index(
                core, L, x, qkv, positions, fuse_idx=fuse_idx
            )
            if L.sliding:
                if use_cute_swa and L.index in b.swa_kv:
                    swa_kv = b.swa_kv[L.index]
                    swa_k, swa_v = swa_kv
                    heads = qkv.view(rows, d.heads + 2 * d.kv_heads, core.pad_dim)
                    assert o_in_swa is not None
                    o_in = o_in_swa
                    # Snapshot past window [past - win_past, past) BEFORE storing new tokens so
                    # `enable_swa_scratch_reuse=True` cannot alias unread past blocks, then store
                    # all new tokens in one batch for full prefix-cache fork compatibility.
                    for (j, row0, n, _), past in zip(plan.ctx, plan.ctx_past):
                        q_j = heads[row0 : row0 + n, : d.heads, : d.head_dim]
                        k_j = heads[row0 : row0 + n, d.heads : d.heads + d.kv_heads, : d.head_dim]
                        v_j = heads[row0 : row0 + n, d.heads + d.kv_heads :, : d.head_dim]
                        gate_j = gate_logits[row0 : row0 + n]
                        out_j = o_in[row0 : row0 + n]
                        if past == 0:
                            swa_prefill(
                                q_j,
                                k_j,
                                v_j,
                                past_len=0,
                                window_size=core.window,
                                gate=gate_j,
                                sm_scale=core.softmax_scale,
                                out=out_j,
                            )
                        else:
                            win_past = min(past, core.window - 1)
                            k_seg = swa_k_buf[: win_past + n]
                            v_seg = swa_v_buf[: win_past + n]
                            swa_prepare_kv(
                                swa_k,
                                swa_v,
                                plan.swa_table[j],
                                k_j,
                                v_j,
                                past_len=past,
                                window_size=core.window,
                                k_out=k_seg,
                                v_out=v_seg,
                            )
                            swa_prefill(
                                q_j,
                                k_seg,
                                v_seg,
                                past_len=win_past,
                                window_size=core.window,
                                gate=gate_j,
                                sm_scale=core.softmax_scale,
                                out=out_j,
                            )
                    _store_kv(core, swa_kv, qkv, plan.req, positions, plan.swa_table)
                    if plan.gen < rows:
                        swa_decode(
                            heads[plan.gen :, : d.heads, : d.head_dim],
                            swa_k,
                            swa_v,
                            plan.swa_table,
                            plan.req[plan.gen :],
                            positions[plan.gen :],
                            gate=gate_logits[plan.gen :],
                            softmax_scale=core.softmax_scale,
                            window=core.window,
                            out=o_in[plan.gen :],
                        )
                else:
                    if attn is None:
                        attn = torch.empty(rows, d.heads * core.pad_dim, dtype=h.dtype, device=dev)
                    thop_attention(
                        q=qkv,
                        output=attn,
                        local_layer_idx=b.pool_row[L.index],
                        num_heads=d.heads,
                        num_kv_heads=d.kv_heads,
                        head_size=core.pad_dim,
                        q_scaling=core.q_scaling,
                        attention_window_size=core.window,
                        **step,
                        **_CALL_CONSTANTS,
                    )
                    o_in = triton_gate_slice_out(attn, gate_logits, d.heads)
            else:
                o_in = self._sparse_layer(
                    L,
                    qkv,
                    gate_logits,
                    idx_tensors,
                    positions,
                    plan,
                    sel,
                    gen_sel,
                    region_ids,
                    gen_scores_buf,
                )
            if piece is not None and L.tg_meta is not None and L.norm_next is not None:
                x = piece.apply(core, L, o_in)
                continue
            x, prequant = _post_attn_norm(core, L, o_in, residual)
            if L.router is None:
                x = _dense_mlp_and_norm(core, L, x, residual)
            else:
                x = _moe_and_norm(
                    core,
                    L,
                    x,
                    residual,
                    pad_rows,
                    prequant=prequant,
                    cur_stream=cur_stream,
                    dp_counts=dp_counts,
                )
        final = _final_norm(core, residual)
        if return_pre_norm_residual:
            return final, residual.to(d.dtype)
        return final


class DecodeTarget:
    """The specialization: routed to only when there are no context rows, one row per
    request."""

    def __init__(self, core: Step5PreviewModelingV2) -> None:
        """Take the per-layer weight views this target's forward reads, once."""
        self.core = core
        self._contract_pending = step_contract_enabled()
        self._norm0 = core.w["l0_norm1"]
        self._layers = _layer_views(core)

    def _check_step_contract(self, md) -> None:
        """Opt-in first-forward fail-fast: calling `step_args` reads every metadata field
        this target consumes, so an upstream rename surfaces here rather than mid-forward."""
        if not self._contract_pending:
            return
        try:
            self.step_args(md)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def step_args(self, md: TrtllmAttentionMetadata, gen_p: int = 1) -> dict:
        """The batch state the sliding-layer attention calls of one step share. States the
        two context counts instead of reading them back: this target runs only when there
        are none."""
        step = _step_args(md)
        step["num_contexts"] = 0
        step["num_ctx_tokens"] = 0
        step["predicted_tokens_per_seq"] = gen_p
        return step

    def _sparse_layer(
        self,
        L: _Layer,
        qkv: torch.Tensor,
        gate_logits: torch.Tensor,
        idx_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        req: torch.Tensor,
        table: torch.Tensor,
        kz_table: torch.Tensor,
        columns: int,
        scores_buf: torch.Tensor,
        sel: torch.Tensor,
        gen_p: int = 1,
    ) -> torch.Tensor:
        """A sparse layer's decode/verify attention core + fused sigmoid gate (`gen_p`
        tokens per request: 1 for standard decode, `K+1` for speculative verify).
        Returns flat `[T, H * 192]` bf16 ready for `o_proj`."""
        core = self.core
        d = core.dims
        b = core._bound
        assert b is not None
        i = L.index
        rows = qkv.shape[0]
        kv = b.kv[i]
        q, k, z, w = idx_tensors
        csa_decode_store(
            k,
            z,
            b.kz[i],
            b.summary[i],
            table,
            req,
            positions,
            gen_p,
            b.tokens_per_block,
            core.region,
            kz_block_table=kz_table,
        )
        csa_select(
            q,
            w,
            b.summary[i],
            table,
            req,
            positions,
            d.kv_heads,
            columns,
            scores_buf=scores_buf,
            out_sel=sel,
            deterministic=_TOPK_DETERMINISTIC,
            gen_p=gen_p,
        )
        q_3d = qkv.view(rows, d.heads + 2 * d.kv_heads, core.pad_dim)[:, : d.heads]
        return sparse_gqa(
            q=q_3d,
            k_cache=kv[0],
            v_cache=kv[1],
            block_table=table,
            selected_tokens=sel,
            request_indices=req,
            gate=gate_logits,
            tokens_per_block=b.tokens_per_block,
            softmax_scale=core.softmax_scale,
            gen_p=gen_p,
            wave=_STEP5_SPARSE_WAVE,
        )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        return_pre_norm_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        core = self.core
        md = attn_metadata
        self._check_step_contract(md)
        d = core.dims

        h = (
            nn.functional.embedding(input_ids, core.w["embed"])
            if inputs_embeds is None
            else inputs_embeds
        )
        rows = h.shape[0]
        dev = h.device
        positions = position_ids.view(-1)
        dp_counts = core._dp_counts(md, rows)
        pad_rows = (max(dp_counts) - rows) if dp_counts else 0

        num_seqs = int(md.num_seqs)
        assert num_seqs > 0 and rows % num_seqs == 0, (
            f"DecodeTarget expects uniform rows per sequence (rows={rows}, num_seqs={num_seqs})"
        )
        gen_p = rows // num_seqs
        step = self.step_args(md, gen_p=gen_p)

        b = core._bound
        assert b is not None
        region = core.region
        if gen_p == 1:
            req = torch.arange(num_seqs, dtype=torch.int32, device=dev)
        else:
            req = torch.arange(num_seqs, dtype=torch.int32, device=dev).repeat_interleave(gen_p)
        table = _slot_table(core, md, num_seqs)
        kz_table = _kz_slot_table(core, md, num_seqs, table)
        swa_table = _swa_slot_table(core, md, num_seqs)
        columns = max(1, -(-md.max_seq_len // region))
        use_cute_swa_decode = (
            core._use_swa_decode_cute
            and swa_table is not None
            and swa_decode.supports(dev, d.head_dim, d.kv_heads, rows)
            and not getattr(md, "is_spec_dec_tree", False)
        )
        cur_stream = torch.cuda.current_stream(dev) if dev.type == "cuda" else None

        qkv = torch.empty(
            rows, (d.heads + 2 * d.kv_heads) * core.pad_dim, dtype=h.dtype, device=dev
        )
        attn = (
            None
            if use_cute_swa_decode
            else torch.empty(rows, d.heads * core.pad_dim, dtype=h.dtype, device=dev)
        )
        sel = torch.empty(
            d.kv_heads, rows, region * (core.region_topk + 1), dtype=torch.int32, device=dev
        )
        scores_buf = torch.empty(d.kv_heads * rows, columns, dtype=torch.float32, device=dev)

        residual = h.float()
        x = cuda_tile_rms_norm(
            residual, self._norm0, core.eps, _NORM_PERSISTENT, _NORM_GATHER, _ZERO_CENTRED
        ).to(d.dtype)
        sparse_pages = swa_pages = None
        if use_cute_swa_decode and d.kv_heads == 1:
            # Pure decode has the same number of consecutive rows for each sequence.
            page_cols = (positions.long() // b.tokens_per_block).view(num_seqs, gen_p)
            sparse_pages = _decode_pages(table, page_cols)
            swa_pages = _decode_pages(swa_table, page_cols)
        for L in self._layers:
            paged_kv = None
            swa_kv = None
            if L.sliding:
                swa_kv = b.swa_kv.get(L.index) if use_cute_swa_decode else None
                if swa_kv is not None and swa_pages is not None:
                    paged_kv = (*swa_kv, swa_pages)
            elif sparse_pages is not None:
                paged_kv = (*b.kv[L.index], sparse_pages)
            gate_logits, idx_tensors, kv_stored = _project_qkv_and_index(
                core, L, x, qkv, positions, fuse_idx=True, paged_kv=paged_kv
            )
            if L.sliding:
                if swa_kv is not None:
                    if not kv_stored:
                        _store_kv(core, swa_kv, qkv, req, positions, swa_table)
                    q_3d = qkv.view(rows, d.heads + 2 * d.kv_heads, core.pad_dim)[:, : d.heads]
                    o_in = swa_decode(
                        q=q_3d,
                        k_cache=swa_kv[0],
                        v_cache=swa_kv[1],
                        block_table=swa_table,
                        request_indices=req,
                        positions=positions,
                        gate=gate_logits,
                        softmax_scale=core.softmax_scale,
                        window=core.window,
                    )
                else:
                    if attn is None:
                        attn = torch.empty(rows, d.heads * core.pad_dim, dtype=h.dtype, device=dev)
                    thop_attention(
                        q=qkv,
                        output=attn,
                        local_layer_idx=b.pool_row[L.index],
                        num_heads=d.heads,
                        num_kv_heads=d.kv_heads,
                        head_size=core.pad_dim,
                        q_scaling=core.q_scaling,
                        attention_window_size=core.window,
                        **step,
                        **_CALL_CONSTANTS,
                    )
                    o_in = triton_gate_slice_out(attn, gate_logits, d.heads)
            else:
                if not kv_stored:
                    _store_kv(core, b.kv[L.index], qkv, req, positions, table)
                o_in = self._sparse_layer(
                    L,
                    qkv,
                    gate_logits,
                    idx_tensors,
                    positions,
                    req,
                    table,
                    kz_table,
                    columns,
                    scores_buf,
                    sel,
                    gen_p=gen_p,
                )
            x, prequant = _post_attn_norm(core, L, o_in, residual)
            if L.router is None:
                x = _dense_mlp_and_norm(core, L, x, residual)
            else:
                x = _moe_and_norm(
                    core,
                    L,
                    x,
                    residual,
                    pad_rows,
                    prequant=prequant,
                    cur_stream=cur_stream,
                    dp_counts=dp_counts,
                )
        final = _final_norm(core, residual)
        if return_pre_norm_residual:
            return final, residual.to(d.dtype)
        return final


class Step5TokenEmbedding(nn.Module):
    """Use the decoder's replicated vocabulary table, including after meta materialization."""

    def __init__(self, weights: nn.ParameterDict) -> None:
        super().__init__()
        self._get_weight = partial(weights.__getitem__, "embed")
        self.num_embeddings, self.embedding_dim = weights["embed"].shape

    @property
    def weight(self) -> torch.Tensor:
        return self._get_weight()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return nn.functional.embedding(input_ids, self.weight)


class Step5MTPSharedHead(nn.Module):
    """Untied per-layer MTP output head (`shared_head.norm` + `shared_head.output`)
    with optional rowwise FP8 quantization (`STEP5_MTP_HEAD_FP8=1`, default on) and
    SM103 CuTe fused norm/quant + W8A16 GEMV."""

    def __init__(self, core: Step5PreviewModelingV2, layer_idx: int) -> None:
        super().__init__()
        self.core = core
        self.layer_idx = layer_idx
        self.shard_max_rows = 0
        self._head_w_fp8_nk: torch.Tensor | None = None
        self._head_s_fp8_n: torch.Tensor | None = None
        self._head_s_fp8_1n: torch.Tensor | None = None
        self._head_out_nk: torch.Tensor | None = None
        self._head_out_t: torch.Tensor | None = None

    def prepare_weights(self) -> None:
        w = self.core.w[f"l{self.layer_idx}_head_out"]
        # Use row-wise FP8 draft weights by default for lower projection latency.
        # Set STEP5_MTP_HEAD_FP8=0 to compare draft predictions with the BF16 head.
        use_fp8 = os.environ.get("STEP5_MTP_HEAD_FP8", "1") != "0"
        if use_fp8 and w.is_cuda and w.shape[0] % 16 == 0:
            amax = w.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
            scale_w = (amax / 448.0).to(torch.float32)
            w_q = (w.float() / scale_w).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            self._head_w_fp8_nk = w_q.contiguous()
            self._head_s_fp8_n = scale_w.squeeze(-1).contiguous()
            self._head_s_fp8_1n = scale_w.t().contiguous()
            self._head_out_nk = None
            self._head_out_t = None
        else:
            self._head_out_nk = w.contiguous()
            self._head_out_t = self._head_out_nk.t()
            self._head_w_fp8_nk = None
            self._head_s_fp8_n = None
            self._head_s_fp8_1n = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: nn.Module,
        attn_metadata: AttentionMetadata,
        return_context_logits: bool = True,
    ) -> torch.Tensor:
        del lm_head, attn_metadata, return_context_logits
        core = self.core
        d = core.dims
        head_norm = core.w[f"l{self.layer_idx}_head_norm"]
        h_bf16 = hidden_states.to(d.dtype)
        m_rows = h_bf16.shape[0]
        if m_rows == 0:
            out_cols = (
                d.lm_head_rows
                if (d.attention_dp or core.model_config.mapping.tp_size == 1)
                else d.vocab
            )
            return torch.empty((0, out_cols), dtype=d.dtype, device=h_bf16.device)
        if self._head_w_fp8_nk is not None:
            if m_rows in (1, 2):
                h_n = torch.empty_like(h_bf16)
                mtp_init_res_norm(h_bf16, head_norm, out_bf16=h_n, eps=core.eps)
                logits = mtp_fp8_gemv(h_n, self._head_w_fp8_nk, self._head_s_fp8_n)
            else:
                a_q = torch.empty(
                    (m_rows, d.hidden), dtype=torch.float8_e4m3fn, device=h_bf16.device
                )
                scale_a = torch.empty((m_rows, 1), dtype=torch.float32, device=h_bf16.device)
                mtp_init_res_norm(h_bf16, head_norm, out_fp8=a_q, out_scale=scale_a, eps=core.eps)
                logits = torch._scaled_mm(
                    a_q,
                    self._head_w_fp8_nk.t(),
                    scale_a=scale_a,
                    scale_b=self._head_s_fp8_1n,
                    out_dtype=d.dtype,
                )
        else:
            h_n = torch.empty_like(h_bf16)
            mtp_init_res_norm(h_bf16, head_norm, out_bf16=h_n, eps=core.eps)
            head_nk = self._head_out_nk
            if head_nk is None:
                head_nk = core.w[f"l{self.layer_idx}_head_out"]
            logits = mtp_bf16_projection(h_n, head_nk, self._head_out_t)
        mapping = core.model_config.mapping
        # The MTP sampler combines shard maxima and breaks ties by global token ID.
        if d.attention_dp or mapping.tp_size == 1 or m_rows <= self.shard_max_rows:
            return logits
        tp_pg = None if not mpi_disabled() else torch.distributed.group.WORLD
        gathered = allgather(logits.contiguous(), None, mapping.tp_group, tp_pg)
        # Each rank contributes consecutive vocabulary columns for every request.
        if m_rows == 1:
            return gathered.view(1, -1)[:, : d.vocab]
        shards = gathered.view(mapping.tp_size, m_rows, logits.shape[1])
        return torch.cat(shards.unbind(0), dim=1)[:, : d.vocab].contiguous()


class Step5MTPLayerModule(nn.Module):
    """One Step-5 MTP layer (`L92`, `L93`, or `L94`) executing on the shared
    Layer 92 SWA-512 KV pool (`stateless_3head_share_l92kv`)."""

    def __init__(self, core: Step5PreviewModelingV2, layer_idx: int) -> None:
        super().__init__()
        self.core = core
        self.layer_idx = layer_idx
        self.shared_head = Step5MTPSharedHead(core, layer_idx)
        self._views: dict[str, torch.Tensor] = {}

    def prepare_weights(self) -> None:
        w = self.core.w
        p = f"l{self.layer_idx}_"
        self._views = {
            "enorm": w[p + "enorm"],
            "hnorm": w[p + "hnorm"],
            "eh_proj": w[p + "eh_proj"].t(),
            "norm1": w[p + "norm1"],
            "qkvg": w[p + "qkvg"].t(),
            "q_norm": w[p + "q_norm"],
            "k_norm": w[p + "k_norm"],
            "o": w[p + "o"].t(),
            "norm2": w[p + "norm2"],
            "gu": w[p + "gu"].t(),
            "dn": w[p + "dn"].t(),
        }
        self.shared_head.prepare_weights()

    def forward(
        self,
        input_ids: torch.IntTensor,
        position_ids: torch.IntTensor,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        embed_tokens: nn.Module | None = None,
        all_rank_num_tokens=None,
        **kwargs,
    ) -> torch.Tensor:
        del all_rank_num_tokens, kwargs
        core = self.core
        d = core.dims
        v = self._views
        md = attn_metadata
        core._ensure_rope(md.max_seq_len, core.w["embed"].device)
        if core._bound is None or md.kv_cache_manager is not core._bound.cm:
            core._bind(md)
        b = core._bound
        assert b is not None

        rows = hidden_states.shape[0]
        dev = hidden_states.device
        if rows == 0:
            return torch.empty((0, d.hidden), dtype=d.dtype, device=dev)

        embed_w = (
            getattr(embed_tokens, "weight", None) if embed_tokens is not None else core.w["embed"]
        )
        if embed_w is not None:
            eh_in = mtp_embed_dual_norm_concat(
                input_ids,
                embed_w,
                hidden_states,
                v["enorm"],
                v["hnorm"],
                eps=core.eps,
            )
        else:
            e = (
                embed_tokens(input_ids)
                if embed_tokens is not None
                else nn.functional.embedding(input_ids, core.w["embed"])
            )
            en = cuda_tile_rms_norm(
                e.float(), v["enorm"], core.eps, _NORM_PERSISTENT, _NORM_GATHER, _ZERO_CENTRED
            ).to(d.dtype)
            hn = cuda_tile_rms_norm(
                hidden_states.float(),
                v["hnorm"],
                core.eps,
                _NORM_PERSISTENT,
                _NORM_GATHER,
                _ZERO_CENTRED,
            ).to(d.dtype)
            eh_in = torch.cat([en, hn], dim=-1)
        h = step5_bf16_mm(eh_in, v["eh_proj"])

        residual = torch.empty((rows, d.hidden), dtype=torch.float32, device=dev)
        x = torch.empty_like(h)
        mtp_init_res_norm(h, v["norm1"], res_fp32=residual, out_bf16=x, eps=core.eps)
        positions = position_ids.view(-1)

        qkv = torch.empty(
            rows, (d.heads + 2 * d.kv_heads) * core.pad_dim, dtype=d.dtype, device=dev
        )
        attn = torch.empty(rows, d.heads * core.pad_dim, dtype=d.dtype, device=dev)
        qkvg = step5_bf16_mm(x, v["qkvg"])
        q_dim = d.heads * d.head_dim
        kv_dim = d.kv_heads * d.head_dim
        triton_qkv_qk_norm_rope_pad(
            qkvg,
            v["q_norm"],
            v["k_norm"],
            core._rope[core._layer_rope[0]],
            positions,
            qkv,
            d.heads,
            d.kv_heads,
            core.eps,
            write_pad_zero=True,
        )
        gate_logits = qkvg[:, q_dim + 2 * kv_dim :]

        step = _step_args(md)
        step["num_contexts"] = md.num_contexts
        step["num_ctx_tokens"] = md.num_ctx_tokens
        num_gens = md.num_seqs - md.num_contexts
        gen_rows = rows - md.num_ctx_tokens
        step["predicted_tokens_per_seq"] = (
            (gen_rows // num_gens) if (num_gens > 0 and gen_rows > 0) else 1
        )
        thop_attention(
            q=qkv,
            output=attn,
            local_layer_idx=b.pool_row[d.num_layers],
            num_heads=d.heads,
            num_kv_heads=d.kv_heads,
            head_size=core.pad_dim,
            q_scaling=core.q_scaling,
            attention_window_size=core.window,
            **step,
            **_CALL_CONSTANTS,
        )
        o_in = triton_gate_slice_out(attn, gate_logits, d.heads)
        o_partial = step5_bf16_mm(o_in, v["o"])
        mnnvl_ar = core._mnnvl_ar
        nvlink = core._nvlink
        if mnnvl_ar is not None and 1 <= rows <= mnnvl_ar.max_rows:
            x2 = collectives.tp_norm(mnnvl_ar, o_partial, residual, v["norm2"], core.eps)[0]
        elif nvlink is not None and nvlink.mode == "tp4" and 1 <= rows <= _NVLINK_MAX_DECODE_ROWS:
            x2 = collectives.tp_norm(
                nvlink,
                o_partial,
                residual,
                v["norm2"],
                core.eps,
                fp32_wire=True,
                lamport=core._use_tp4_lamport_moe,
            )[0]
        elif d.attn_tp == 1:
            x2 = torch.empty_like(o_partial)
            mtp_add_residual(o_partial, residual, v["norm2"], out_bf16=x2, eps=core.eps)
        elif core._nvls_prefill is not None and rows > _NVLINK_MAX_DECODE_ROWS:
            x2 = collectives.tp_norm(core._nvls_prefill, o_partial, residual, v["norm2"], core.eps)[
                0
            ]
        else:
            x2 = triton_add_zero_centred_rmsnorm(
                core._sum_bf16(o_partial), residual, v["norm2"], core.eps
            )
        mlp_partial = _swiglu_mlp(
            x2, v["gu"], v["dn"], float(core.text_config.swiglu_limit_for(self.layer_idx))
        )
        if mnnvl_ar is not None and 1 <= rows <= mnnvl_ar.max_rows:
            return collectives.tp_add(mnnvl_ar, mlp_partial, residual)
        if nvlink is not None and nvlink.mode == "tp4" and 1 <= rows <= _NVLINK_MAX_DECODE_ROWS:
            return collectives.tp_add(nvlink, mlp_partial, residual)
        if d.attn_tp == 1:
            out_bf16 = torch.empty_like(mlp_partial)
            mtp_add_residual(mlp_partial, residual, out_bf16=out_bf16)
            return out_bf16
        residual.add_(core._sum_bf16(mlp_partial).float())
        return residual.to(d.dtype)


class Step5MTPDraftModel(nn.Module):
    """Draft container exposed to `MTPEagleWorker` (`draft_model.mtp_layers`)."""

    def __init__(self, core: Step5PreviewModelingV2, lm_head: nn.Module, logits_processor) -> None:
        super().__init__()
        self.embed_tokens = core.embed_tokens
        self.lm_head = lm_head
        self.logits_processor = logits_processor
        self.mtp_layers = nn.ModuleList(
            [Step5MTPLayerModule(core, idx) for idx in core.dims.mtp_layers]
        )

    def prepare_weights(self) -> None:
        for layer in self.mtp_layers:
            layer.prepare_weights()


class ModelingV2Step5PreviewNvfp4Sm103Unified(
    DecoderModelForCausalLM[Step5PreviewModelingV2, PretrainedConfig]
):
    """The Step-5 language decoder shell: lm_head, logits, and KV cache requirements."""

    step_targets = (PrefillTarget, DecodeTarget)
    copy_plan = _STEP5_COPY_PLAN
    runtime_hooks = _STEP5_RUNTIME_HOOKS

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config=None) -> str:
        """The sparse layers' indexer state is a KV cache manager V2 buffer."""
        return "V2"

    @classmethod
    def requires_kv_cache_manager_v2(cls, pretrained_config=None) -> bool:
        return True

    @classmethod
    def get_num_mtp_layers(cls, pretrained_config=None) -> int:
        """Step-5 MTP shares Layer 92's single SWA-512 KV cache across heads L92..L94."""
        return 1

    def __init__(self, model_config: ModelConfig):
        # Adopt the composite's text config as the model's config, in place: everything
        # that sizes the pools and the step reads `model_config.pretrained_config`, and
        # the composite carries the decoder's fields only under `text_config`. The core
        # keeps the composite.
        composite = model_config.pretrained_config
        text = getattr(composite, "text_config", None) or composite
        model_config.pretrained_config = text
        super().__init__(
            Step5PreviewModelingV2(model_config, composite),
            config=model_config,
            hidden_size=text.hidden_size,
            vocab_size=text.vocab_size,
        )
        self._image_token_id = int(getattr(composite, "image_token_id", 128001))
        self._mm_token_ids: torch.Tensor | None = None
        self._step_fold: Step5StoreFold | None = None
        self.spec_config = model_config.spec_config
        self.draft_model: Step5MTPDraftModel | None = None
        self.spec_worker = None
        if self.spec_config is not None and self.spec_config.spec_dec_mode.is_mtp_eagle_one_model():
            spec = self.spec_config
            mapping = model_config.mapping
            linear_rejection = (
                spec.use_rejection_sampling
                and spec.max_draft_len == 3
                and spec.is_linear_tree
                and not spec.draft_len_schedule
                and not getattr(spec, "use_dynamic_tree", False)
            )
            full_tp_rejection = (
                linear_rejection
                and not mapping.enable_attention_dp
                and mapping.tp_size == mapping.world_size
            )
            self.draft_model = Step5MTPDraftModel(self.model, self.lm_head, self.logits_processor)
            self.spec_worker = Step5MtpEagleWorker(
                spec,
                model_config,
                use_separate_draft_kv_cache=False,
                mapping=mapping,
                spec_decode_fast_paths=full_tp_rejection,
                vectorized_rejection_rows=linear_rejection,
            )
            self.spec_worker.set_draft_model(self.draft_model)
            # Off by default. Enable for captured full-TP MTP3 decode to scatter sampler
            # outputs at the graph tail and overlap their host readback on a side stream.
            if full_tp_rejection and os.environ.get("TRTLLM_STEP5_FOLD_STORE", "0") == "1":
                self._step_fold = Step5StoreFold()
                self.runtime_hooks = replace(
                    self.runtime_hooks, spec_step_fold=self._step_fold, sampler_d2h_side_stream=True
                )

    @property
    def multimodal_token_ids(self) -> torch.Tensor:
        """`<im_patch>`, the placeholder whose embeddings the vision rows replace. It is
        in vocabulary (128001 < 128896), so the executor's default `>= vocab_size` would
        select nothing. Built on first read (`__init__` runs under meta init)."""
        if self._mm_token_ids is None:
            self._mm_token_ids = torch.tensor([self._image_token_id], dtype=torch.int32)
        return self._mm_token_ids

    def load_weights(self, weights, *args, **kwargs):
        _weights.TEXT_WEIGHTS.load(self, weights)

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
    ):
        spec_input_ids = kwargs.pop("spec_input_ids", None)
        if self.spec_worker is None:
            return super().forward(
                attn_metadata=attn_metadata,
                input_ids=input_ids,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                return_context_logits=return_context_logits,
                spec_metadata=spec_metadata,
                lora_params=lora_params,
                **kwargs,
            )
        assert spec_metadata is not None, "spec_worker is enabled but spec_metadata is None"
        final, pre_norm_residual = self.model(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_pre_norm_residual=True,
            **kwargs,
        )
        if attn_metadata.padded_num_tokens is not None:
            n = attn_metadata.num_tokens
            final = final[:n]
            pre_norm_residual = pre_norm_residual[:n]
        rows = nn.functional.embedding(spec_metadata.gather_ids, final)
        logits = self.logits_processor.forward(rows, self.lm_head, attn_metadata, True)
        spec_token_ids = spec_input_ids if spec_input_ids is not None else input_ids
        spec_position_ids = position_ids
        if attn_metadata.padded_num_tokens is not None:
            n = attn_metadata.num_tokens
            if spec_token_ids is not None:
                spec_token_ids = spec_token_ids[:n]
            if spec_position_ids is not None:
                spec_position_ids = spec_position_ids[..., :n]
        outputs = self.spec_worker(
            input_ids=spec_token_ids,
            position_ids=spec_position_ids,
            hidden_states=pre_norm_residual,
            logits=logits,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=self.draft_model,
            resource_manager=kwargs.get("resource_manager"),
        )
        if self._step_fold is not None:
            return self._step_fold.graph_tail(outputs, attn_metadata, spec_metadata)
        return outputs

    def post_load_weights(self):
        super().post_load_weights()
        self.model.post_load_weights()
        if self.draft_model is not None:
            self.draft_model.prepare_weights()
            self._prepare_draft_argmax()

    def _prepare_draft_argmax(self) -> None:
        """Exchange only the maxima of equal vocabulary shards for greedy MTP drafts."""
        draft = self.draft_model
        worker = self.spec_worker
        spec = self.spec_config
        if draft is None or worker is None or spec is None:
            return
        mapping = self.model.model_config.mapping
        d = self.model.dims
        exchange = None
        if (
            vocab_parallel_argmax_enabled()
            and not getattr(spec, "use_dynamic_tree", False)
            and not spec.use_rejection_sampling
            and not spec.needs_separate_draft_weights
            and worker.guided_decoder is None
            and not mapping.enable_attention_dp
            and mapping.tp_size > 1
            and d.lm_head_rows * mapping.tp_size == d.vocab
        ):
            exchange = create_tp_key_exchange(mapping, self.model.model_config.max_num_tokens)
        worker.key_exchange = exchange
        for layer in draft.mtp_layers:
            layer.shared_head.shard_max_rows = exchange.MAX_ROWS if exchange is not None else 0

    def set_guided_decoder(self, guided_decoder) -> bool:
        """Guided decoding is not wired into this target."""
        return False


class Step5PreviewNvfp4Sm103UnifiedForConditionalGenerationV2(MultimodalModelForCausalLM):
    """The routed Modeling V2 composite: Step-5 language decoder plus perception vision tower."""

    llm_class = ModelingV2Step5PreviewNvfp4Sm103Unified
    mm_encoder_specs = {
        "vision": MultimodalEncoderSpec(
            VisionTower, ("vision_model.", "vit_large_projector."), ("image",)
        )
    }

    @classmethod
    def get_num_mtp_layers(cls, pretrained_config=None) -> int:
        return cls.llm_class.get_num_mtp_layers(pretrained_config)

    @classmethod
    def requires_kv_cache_manager_v2(cls, pretrained_config=None) -> bool:
        return cls.llm_class.requires_kv_cache_manager_v2(pretrained_config)

    def get_language_model_extra_forward_kwargs(
        self,
        *,
        raw_input_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> dict[str, object]:
        del kwargs
        if raw_input_ids is not None and getattr(self.llm, "spec_worker", None) is not None:
            return {"spec_input_ids": raw_input_ids}
        return {}

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__(model_config)
        if "vision" in self.mm_encoders:
            vision = self.mm_encoders["vision"]
            if isinstance(vision, VisionTower):
                vision.configure_budget(int(model_config.max_num_tokens))

    @property
    def model(self) -> Step5PreviewModelingV2:
        return self.llm.model

    @property
    def copy_plan(self) -> CopyPlan:
        return self.llm.copy_plan

    def post_load_weights(self) -> None:
        self.llm.post_load_weights()
        for tower in self.mm_encoders.values():
            post_load = getattr(tower, "post_load_weights", None)
            if post_load is not None:
                post_load()

    def set_guided_decoder(self, guided_decoder) -> bool:
        return self.llm.set_guided_decoder(guided_decoder)
