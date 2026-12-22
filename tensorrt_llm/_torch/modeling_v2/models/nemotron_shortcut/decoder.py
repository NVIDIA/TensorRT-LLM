# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed text decoder with wide residual connections, GDP and shortcut MoE."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends import AttentionMetadata

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.distributed.allreduce_helper import force_all_reduce_deterministic
from tensorrt_llm._torch.distributed.communicator import pp_recv_tensors, pp_send_tensors
from tensorrt_llm._torch.modeling_v2._features import MoeLoadBalancer, PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import allreduce, allreduce_group_args
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.moe.eplb import EplbLayer, EplbLayers, eplb_call
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.modules.logits_cast import widen_logits_to_fp32
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.peft.lora.layer import LoraLayer, LoraModuleType
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from tensorrt_llm._torch.utils import get_moe_graph_padding
from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
from tensorrt_llm.logger import logger

from .attention_metadata import attention_step_args
from .gdp import GdpStep, gdp_mixer, prepare_gdp_step
from .indexer import IndexPlan, IndexState
from .lora import ShortcutLoraOwner
from .moe import clamped_relu2, grouped_experts, routing_weights
from .ops.attention.qsa_paged_kv_store_nvfp4 import (
    qsa_paged_kv_store_nvfp4,
    qsa_paged_kv_store_nvfp4_sm90,
)
from .ops.attention.qsa_paged_sparse_gqa_nvfp4 import (
    qsa_paged_sparse_gqa_nvfp4,
    qsa_paged_sparse_gqa_nvfp4_sm90,
)
from .ops.gemm.grouped_mm_sm90 import grouped_mm_sm90

_FIXED_LAUNCH_ROWS = 128


def _breakable_prefill_cuda_graph(feature: PrefillCudaGraph) -> bool:
    """Return True when the engine configures breakable prefill CUDA graphs."""
    return feature.backend == PrefillCudaGraphBackend.BREAKABLE


def _decode_left_uncompiled(feature: PrefillCudaGraph) -> bool:
    """Return True when the prefill backend leaves decode uncompiled."""
    return not feature.compiles_decode


@dataclass(frozen=True)
class _BcgStepState:
    """Per-step host metadata consumed by BreakableCUDAGraph break closures."""

    md: Any
    live: int
    step: dict[str, Any] | None
    plan: IndexPlan | None
    gdp_step: GdpStep | None


_CALL_CONSTANTS = dict(
    output_sf=None,
    k=None,
    v=None,
    is_fused_qkv=True,
    update_kv_cache=True,
    attention_input_type=0,
    is_mla_enable=False,
    mask_type=1,
    q_scaling=1.0,
    quant_mode=0,
    kv_scale_orig_quant=None,
    kv_scale_quant_orig=None,
    # position_embedding_type=0 applies no rotation; the rope_* values are
    # the contract's inert placeholders.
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
    attention_sinks=None,
)

_GDP = "linear_attention"
_MLP = "mlp"
_ATTN_MOE = "shortcut_moe_attn"
_GDP_MOE = "shortcut_moe_gdp"
# Residual-connection names in the checkpoint, per block kind.
_CONNECTIONS = {
    _GDP: ("res",),
    _MLP: ("res",),
    _ATTN_MOE: ("mix", "moe"),
    _GDP_MOE: ("mix", "moe"),
}


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    wide = x.float()
    normalized = wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + eps)
    return normalized.to(x.dtype) * weight


def _apply_candidate_rows(
    num_ctx: int,
    width: int,
    op: Callable[..., torch.Tensor],
    x: torch.Tensor,
    *args: Any,
) -> torch.Tensor:
    """Run a row-local operation at ordinary decode batch size for each MTP position."""
    candidates = x[num_ctx:].unflatten(0, (-1, width)).unbind(1)
    rows = torch.stack([op(group, *args) for group in candidates], dim=1).flatten(0, 1)
    return torch.cat((op(x[:num_ctx], *args), rows)) if num_ctx else rows


def _quantized_projection(
    x: torch.Tensor, *, weight: Any, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    return weight.apply(x)


def _segmented_projection(
    x: torch.Tensor,
    *,
    parts: tuple[Callable[..., torch.Tensor], ...],
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return torch.cat([project(x, out_dtype=out_dtype) for project in parts], dim=-1)


def bind_projection(weight: Any) -> Callable[..., torch.Tensor]:
    """Bind a loaded weight format once; forwards call the resulting projection directly."""
    if isinstance(weight, torch.Tensor):
        return partial(ShortcutDecoder._project, weight=weight)
    if isinstance(weight, list):
        return partial(_segmented_projection, parts=tuple(bind_projection(part) for part in weight))
    return partial(_quantized_projection, weight=weight)


def _verify_single_node_tp8_mpi(world_size: int) -> bool:
    """Return True for an unsplit host-local MPI session, False for a valid split session."""
    from mpi4py import MPI

    from tensorrt_llm import _bootstrap
    from tensorrt_llm._utils import global_mpi_size, mpi_disabled, mpi_rank, mpi_world_size
    from tensorrt_llm.bindings import BuildInfo, MpiComm

    libs = getattr(torch.classes, "loaded_libraries", ())
    has_th = any(os.path.basename(p) in ("libth_common.so", "th_common.dll") for p in libs)
    ready = (
        not mpi_disabled()
        and os.getenv("TRT_LLM_NO_LIB_INIT", "0") != "1"
        and BuildInfo.ENABLE_MULTI_DEVICE
        and getattr(_bootstrap, "_inited", False)
        and has_th
        and MPI.Is_initialized()
        and not MPI.Is_finalized()
    )
    if not ready or mpi_world_size() != world_size or global_mpi_size() < world_size:
        raise RuntimeError("Single-node 8-rank TP requires an initialized MPI instance.")
    if MpiComm.size() != world_size or MpiComm.rank() != mpi_rank():
        raise RuntimeError("Single-node 8-rank TP requires a synchronized C++ MPI session.")
    if global_mpi_size() > world_size:
        return False
    local_size = MpiComm.local_size()
    if local_size != world_size:
        raise RuntimeError(
            f"Single-node 8-rank TP requires {world_size} local MPI ranks; got {local_size}."
        )
    return True


class _TokenEmbeddings(nn.Module):
    """Use the decoder's vocabulary table, including after meta materialization."""

    def __init__(self, weights: nn.ParameterDict) -> None:
        super().__init__()
        # Storing the ParameterDict here would register it as a second child module.
        self._get_weight = partial(weights.__getitem__, "embed")
        self.num_embeddings, self.embedding_dim = weights["embed"].shape

    @property
    def weight(self) -> torch.Tensor:
        return self._get_weight()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return nn.functional.embedding(input_ids.long(), self.weight)


class ShortcutDecoder(DecoderModel):
    nvfp4_kv = False
    bf16_triton_kv = False
    nvfp4_kv_store = qsa_paged_kv_store_nvfp4
    nvfp4_sparse_gqa = qsa_paged_sparse_gqa_nvfp4

    def __init__(self, model_config: Any) -> None:
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        dt = model_config.torch_dtype
        self.attn_dp = mapping.enable_attention_dp
        tp = 1 if self.attn_dp else mapping.tp_size
        tp_rank = 0 if self.attn_dp else mapping.tp_rank
        self.tp_size = tp
        self.dp_size = mapping.tp_size if self.attn_dp else 1
        self.tp_group = list(mapping.tp_group)
        self.deterministic_allreduce = force_all_reduce_deterministic()
        self._init_bcg_state()
        # A request's output is independent of the requests batched with it only under
        # FORCE_DETERMINISTIC=1. The fixed launch shapes this takes cost throughput, and
        # FixedRowsLogitsProcessor disables the engine's bounded context-logits workspace so
        # prompt_logprobs and return_context_logits project all prompt rows at once in FP32.
        # Off by default; enable it when exact independence from co-batched requests is required.
        self.batch_invariant = os.getenv("FORCE_DETERMINISTIC", "0") == "1"
        self._apply_rows = self._fixed_rows if self.batch_invariant else self._direct_rows
        # Batched torch.matmul changes its kernel and reduction order with row count on SM107;
        # the ordered FP32 sum keeps each row independent of its co-batched rows.
        self._blend_streams = (
            self._blend_streams_ordered if self.batch_invariant else self._blend_streams_matmul
        )
        self.tp_reduce = (
            self._identity_reduce
            if self.tp_size == 1
            else self._deterministic_reduce
            if self.deterministic_allreduce
            else self._allreduce
        )
        self._attend = (
            self._attention_nvfp4
            if self.nvfp4_kv
            else self._attention_bf16_triton
            if (self.bf16_triton_kv and cfg.index_topk is not None)
            else self._attention_bf16
        )
        if mapping.tp_size > 1:
            if self.tp_size > 1 and not self.deterministic_allreduce:
                raw_strategy = getattr(model_config, "allreduce_strategy", AllReduceStrategy.AUTO)
                raw_strategy = AllReduceStrategy.AUTO if raw_strategy is None else raw_strategy
                strategy = (
                    AllReduceStrategy[raw_strategy.upper()]
                    if isinstance(raw_strategy, str)
                    else AllReduceStrategy(int(raw_strategy))
                )
                if strategy in (AllReduceStrategy.UB, AllReduceStrategy.LOWPRECISION):
                    raise ValueError(
                        f"allreduce_strategy={strategy.name} is not supported by ShortcutDecoder."
                    )
                tp_spans_nodes = any(
                    mapping.get_node_rank(r) != mapping.node_rank for r in mapping.tp_group
                )
                is_intra_node_tp8 = not tp_spans_nodes and self.tp_size == 8
                if tp_spans_nodes or (
                    is_intra_node_tp8 and strategy == AllReduceStrategy.NCCL_SYMMETRIC
                ):
                    if strategy not in (AllReduceStrategy.AUTO, AllReduceStrategy.NCCL):
                        scope = "across nodes" if tp_spans_nodes else "for 8-rank attention-TP"
                        logger.warning_once(
                            f"Nemotron Shortcut runs allreduce_strategy={strategy.name} as NCCL "
                            f"{scope}.",
                            key=f"shortcut_allreduce_nccl_{scope}_{strategy.name}",
                        )
                    strategy = AllReduceStrategy.NCCL
                elif strategy in (AllReduceStrategy.MNNVL, AllReduceStrategy.SYMM_MEM):
                    logger.warning_once(
                        f"Nemotron Shortcut runs allreduce_strategy={strategy.name} as AUTO; "
                        f"its attention-TP all-reduce has no {strategy.name} kernel.",
                        key=f"shortcut_allreduce_{strategy.name}",
                    )
                    strategy = AllReduceStrategy.AUTO
                # _verify_single_node_tp8_mpi checks local_size == world_size, so it applies
                # only to single-node 8-rank worlds (not 2x8 PP2 x TP8).
                if (
                    is_intra_node_tp8
                    and mapping.world_size == 8
                    and strategy != AllReduceStrategy.NCCL
                ):
                    if not _verify_single_node_tp8_mpi(mapping.world_size):
                        if strategy != AllReduceStrategy.AUTO:
                            raise RuntimeError(
                                "Single-node 8-rank TP IPC requires an unsplit MPI instance."
                            )
                        logger.warning_once(
                            "Nemotron Shortcut runs allreduce_strategy=AUTO as NCCL in a split "
                            "MPI session.",
                            key="shortcut_allreduce_nccl_split_mpi_AUTO",
                        )
                        strategy = AllReduceStrategy.NCCL
                ar_strategy = int(strategy)
            else:
                ar_strategy = int(AllReduceStrategy.NCCL)
            self.allreduce_args = allreduce_group_args(mapping, strategy=ar_strategy)
        else:
            self.allreduce_args = {}
        self.process_group = self.allreduce_args.get("process_group")
        self.dp_rank = mapping.tp_rank
        self.pp_size = mapping.pp_size
        self.is_first_pp = mapping.is_first_pp_rank()
        self.is_last_pp = mapping.is_last_pp_rank()
        self.dtype = dt
        self.vocab_size = cfg.vocab_size
        self.kinds = list(cfg.block_types)
        self.num_layers = len(self.kinds)
        self.local_layer_ids = list(mapping.pp_layers(self.num_layers))
        self.has_gdp = any(self.kinds[i] in (_GDP, _GDP_MOE) for i in self.local_layer_ids)
        spec = getattr(model_config, "spec_config", None)
        self.mtp_enabled = spec is not None and spec.spec_dec_mode.is_mtp_eagle_one_model()
        self.hidden = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        self.streams = cfg.wide_residual_num_streams
        self.max_forget = cfg.wide_residual_retention_max_forget

        self.clamp = float(cfg.activation_clamp_value)
        # Split query heads across ranks and replicate a single KV head.
        self.head_dim = cfg.head_dim
        self.heads_q = cfg.num_attention_heads // tp
        self.heads_kv_global = cfg.num_key_value_heads
        self.heads_kv = max(1, cfg.num_key_value_heads // tp)
        # Each sparse layer replicates the index projection across ranks.
        self.index_topk = cfg.index_topk
        self.index_dim = cfg.index_head_dim

        self.m = cfg.gdp_num_householder
        self.num_sms = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        self.gdp_heads = cfg.gdp_num_heads // tp
        self.gdp_groups = cfg.gdp_num_groups // tp
        self.gdp_dv = cfg.gdp_head_dim
        self.gdp_dk = cfg.gdp_key_head_dim
        self.gdp_eps = cfg.gdp_norm_eps
        self.gdp_g_clamp_value = cfg.gdp_g_clamp_value
        self.gdp_kernel = cfg.gdp_conv_kernel
        self.gdp_v = self.gdp_heads * self.gdp_dv
        self.gdp_k = self.gdp_groups * self.gdp_dk
        self.gdp_conv_sections = [w // tp for w in cfg.gdp_conv_section_widths]
        self.gdp_conv = sum(self.gdp_conv_sections)
        self.gdp_proj = self.gdp_v + self.gdp_conv + (self.m + 1) * self.gdp_heads

        self.inter = cfg.intermediate_size // tp
        self.shared_inter = cfg.moe_shared_expert_intermediate_size // tp

        # Routed experts: split by expert over EP, by column over MoE-TP.
        ep, moe_tp = mapping.moe_ep_size, mapping.moe_tp_size
        self.num_experts = cfg.n_routed_experts
        self.topk = cfg.num_experts_per_tok
        self.routed_scale = float(cfg.routed_scaling_factor)
        self.latent = cfg.moe_latent_size
        self.expert_inter = cfg.moe_intermediate_size // moe_tp
        self.local_experts = self.num_experts // ep
        self.moe_ep_size = ep
        self.moe_ep_rank = mapping.moe_ep_rank
        self.eplb = EplbLayers()
        self.eplb_host_copies: set[str] = set()
        self.expert_placements: dict[str, EplbLayer] = {}
        from tensorrt_llm._torch.modeling_v2._router_index import moe_eplb_mode

        if moe_eplb_mode(model_config) is not None:
            from .expert_placement import create_placements

            self.eplb, self.expert_placements = create_placements(
                model_config,
                self.kinds,
                (_ATTN_MOE, _GDP_MOE),
                self.num_experts,
                self.topk,
                layer_ids=self.local_layer_ids,
            )

        attention_layers = [i for i in self.local_layer_ids if self.kinds[i] == _ATTN_MOE]
        self.has_local_attention = bool(attention_layers)
        if self.mtp_enabled and self.is_last_pp:
            attention_layers.append(self.num_layers)
        self.index = (
            IndexState(
                self.index_topk,
                attention_layers,
                self.num_sms,
                index_dim=self.index_dim,
                batch_invariant=self.batch_invariant,
                nvfp4_kv=self.nvfp4_kv,
                bf16_triton_kv=self.bf16_triton_kv,
                nvfp4_kv_store=self.nvfp4_kv_store,
                nvfp4_sparse_gqa=self.nvfp4_sparse_gqa,
            )
            if (self.index_topk is not None and attention_layers)
            else None
        )
        self.slices = dict(
            tp_rank=tp_rank, moe_ep_rank=mapping.moe_ep_rank, moe_tp_rank=mapping.moe_tp_rank
        )

        def P(*shape: int, dtype: torch.dtype = dt) -> nn.Parameter:
            return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

        H, f32 = self.hidden, torch.float32
        w = nn.ParameterDict()
        for i in self.local_layer_ids:
            kind = self.kinds[i]
            for conn in _CONNECTIONS[kind]:
                w[f"l{i}_{conn}_read"] = P(self.streams, dtype=f32)
                w[f"l{i}_{conn}_write"] = P(self.streams, dtype=f32)
                w[f"l{i}_{conn}_retain"] = P(self.streams, dtype=f32)
            w[f"l{i}_norm_in"] = P(H)
            if kind in (_GDP, _GDP_MOE):
                self._declare_matrix(w, f"l{i}_gdp_in", (self.gdp_proj, H), P)
                w[f"l{i}_gdp_conv"] = P(self.gdp_conv, self.gdp_kernel)
                w[f"l{i}_gdp_a_log"] = P(self.gdp_heads, dtype=f32)
                w[f"l{i}_gdp_dt_bias"] = P(self.gdp_heads, dtype=f32)
                w[f"l{i}_gdp_norm"] = P(self.gdp_v)
                self._declare_matrix(w, f"l{i}_gdp_out", (H, self.gdp_v), P)
            if kind == _ATTN_MOE:
                self._declare_attention(w, f"l{i}_", P)
            if kind == _MLP:
                self._declare_matrix(w, f"l{i}_up", (self.inter, H), P)
                self._declare_matrix(w, f"l{i}_down", (H, self.inter), P)
            if kind in (_ATTN_MOE, _GDP_MOE):
                w[f"l{i}_shortcut_read"] = P(self.streams, dtype=f32)
                w[f"l{i}_shortcut_norm"] = P(H)
                self._declare_moe(w, f"l{i}_", P)
        if self.mtp_enabled and self.is_last_pp:
            for name in ("enorm", "hnorm", "norm_in", "final_norm"):
                w["mtp_" + name] = P(H)
            self._declare_matrix(w, "mtp_eh", (H, 2 * H), P)
            self._declare_attention(w, "mtp_", P)
            self._declare_moe(w, "mtp_", P)
        if self.is_last_pp:
            w["readout"] = P(self.streams, dtype=f32)
            w["final_norm"] = P(H)
        if self.is_first_pp or (self.mtp_enabled and self.is_last_pp):
            w["embed"] = P(cfg.vocab_size, H)

        self.adapters = nn.ModuleDict()
        if model_config.lora_config is not None:
            for i in self.local_layer_ids:
                kind = self.kinds[i]
                if kind == _ATTN_MOE:
                    slots = {
                        "q": (LoraModuleType.ATTENTION_Q, self.heads_q * self.head_dim),
                        "k": (LoraModuleType.ATTENTION_K, self.heads_kv * self.head_dim),
                        "v": (LoraModuleType.ATTENTION_V, self.heads_kv * self.head_dim),
                        "o": (LoraModuleType.ATTENTION_DENSE, H),
                    }
                elif kind == _MLP:
                    slots = {
                        "up": (LoraModuleType.MLP_H_TO_4H, self.inter),
                        "down": (LoraModuleType.MLP_4H_TO_H, H),
                    }
                else:
                    continue
                group = nn.ModuleDict(
                    {name: LoraLayer([module], [size]) for name, (module, size) in slots.items()}
                )
                group.layer_idx = i
                self.adapters[str(i)] = group

        self.w = w
        self.embed_tokens = _TokenEmbeddings(self.w) if "embed" in self.w else None
        self._layers = None
        self._kv_layer = {}
        self._cache_bound = False
        self.prefill_target = PrefillTarget(self)
        self.decode_target = DecodeTarget(self)

    def __pp_init__(self) -> None:
        # Pipeline stages are already sliced at construction via local_layer_ids.
        pass

    def _init_bcg_state(self) -> None:
        """Initialize replay state and graph-break closures for BreakableCUDAGraph."""
        self._bcg_state: _BcgStepState | None = None
        self._layer_by_id: dict[int, dict[str, Any]] = {}

        @eager_on_graph
        def _bcg_gdp_break(layer_idx: int, x: torch.Tensor, out_buf: torch.Tensor) -> None:
            state = self._bcg_state
            assert state is not None
            live = state.live
            if live == 0:
                out_buf.zero_()
                return
            p = self._layer_by_id[layer_idx]
            out_live = gdp_mixer(self, p, x[:live], state.md, layer_idx, step=state.gdp_step)
            out_buf[:live].copy_(out_live)
            if live < out_buf.shape[0]:
                out_buf[live:].zero_()

        @eager_on_graph
        def _bcg_attn_break(layer_idx: int, x: torch.Tensor, out_buf: torch.Tensor) -> None:
            state = self._bcg_state
            assert state is not None
            live = state.live
            if live == 0:
                out_buf.zero_()
                return
            p = self._layer_by_id[layer_idx]
            u_live = self.attention(
                self._kv_layer[layer_idx],
                p,
                x[:live],
                state.step,
                state.md,
                self.tp_reduce,
                state.plan,
                layer_idx,
                None,
            )
            out_buf[:live].copy_(u_live)
            if live < out_buf.shape[0]:
                out_buf[live:].zero_()

        self._bcg_gdp_break = _bcg_gdp_break
        self._bcg_attn_break = _bcg_attn_break

    def _declare_matrix(
        self,
        weights: nn.ParameterDict,
        name: str,
        shape: tuple[int, ...],
        P: Callable[..., nn.Parameter],
    ) -> None:
        weights[name] = P(*shape)

    def _matrix_view(self, name: str) -> Any:
        weight = self.w[name]
        return bind_projection(weight.t()) if weight.ndim == 2 else weight

    def _declare_attention(
        self, w: nn.ParameterDict, prefix: str, P: Callable[..., nn.Parameter]
    ) -> None:
        qkv_rows = (self.heads_q + 2 * self.heads_kv) * self.head_dim
        self._declare_matrix(w, f"{prefix}qkv", (qkv_rows, self.hidden), P)
        self._declare_matrix(w, f"{prefix}o", (self.hidden, self.heads_q * self.head_dim), P)
        if self.index_topk is not None:
            self._declare_matrix(w, f"{prefix}idx", (2 * self.index_dim, self.hidden), P)

    def _declare_moe(
        self, w: nn.ParameterDict, prefix: str, P: Callable[..., nn.Parameter]
    ) -> None:
        """The post-mixer norm, router and latent / shared experts."""
        placement = self.expert_placements.get(prefix)
        slots = placement.slots.local_slots if placement else self.local_experts
        H = self.hidden
        w[f"{prefix}pre_moe_norm"] = P(H)
        self._declare_matrix(w, f"{prefix}router", (self.num_experts, H), P)
        w[f"{prefix}router_bias"] = P(self.num_experts, dtype=torch.float32)
        self._declare_matrix(w, f"{prefix}fc1_latent", (self.latent, H), P)
        w[f"{prefix}fc2_norm"] = P(self.latent)
        self._declare_matrix(w, f"{prefix}fc2_latent", (H, self.latent), P)
        self._declare_matrix(w, f"{prefix}experts_up", (slots, self.expert_inter, self.latent), P)
        self._declare_matrix(w, f"{prefix}experts_down", (slots, self.latent, self.expert_inter), P)
        self._declare_matrix(w, f"{prefix}shared_up", (self.shared_inter, H), P)
        self._declare_matrix(w, f"{prefix}shared_down", (H, self.shared_inter), P)

    def slot_weights(self, prefix: str) -> dict[str, nn.Parameter]:
        """Per-slot expert weights and scales registered for online migration."""
        head = f"{prefix}experts_"
        return {
            name.removeprefix(head): param
            for name, param in self.w.items()
            if name.startswith(head)
        }

    def bind_eplb_slots(self) -> None:
        """Bind online EPLB slot storage before views capture parameter addresses."""
        for prefix, eplb in self.expert_placements.items():
            if eplb.online and prefix not in self.eplb_host_copies:
                raise RuntimeError(
                    f"Online expert placement of {prefix} has no host expert copies; only "
                    "loading the checkpoint with load_format=AUTO shares them."
                )
            eplb.bind_slots(self.slot_weights(prefix))

    def build_layer_views(self) -> None:
        """Build matrix views and FP32 stream factors after loading the parameters."""
        w = self.w
        layers = []
        for i in self.local_layer_ids:
            kind = self.kinds[i]
            p = {"layer_idx": i, "kind": kind, "norm_in": w[f"l{i}_norm_in"]}
            for conn in _CONNECTIONS[kind]:
                p[f"{conn}_read"] = torch.sigmoid(w[f"l{i}_{conn}_read"])
                p[f"{conn}_write"] = 2.0 * torch.sigmoid(w[f"l{i}_{conn}_write"])
                p[f"{conn}_retain"] = 1.0 - self.max_forget * torch.sigmoid(
                    -w[f"l{i}_{conn}_retain"]
                )
            if kind in (_GDP, _GDP_MOE):
                p["gdp_in"] = self._matrix_view(f"l{i}_gdp_in")
                p["gdp_conv"] = w[f"l{i}_gdp_conv"]
                p["gdp_a_log"] = w[f"l{i}_gdp_a_log"]
                p["gdp_dt_bias"] = w[f"l{i}_gdp_dt_bias"]
                p["gdp_norm"] = w[f"l{i}_gdp_norm"]
                p["gdp_out"] = self._matrix_view(f"l{i}_gdp_out")
            if kind == _ATTN_MOE:
                p.update(self._attention_views(f"l{i}_"))
            if kind == _MLP:
                p["up"] = self._matrix_view(f"l{i}_up")
                p["down"] = self._matrix_view(f"l{i}_down")
            if kind in (_ATTN_MOE, _GDP_MOE):
                p["shortcut_read"] = torch.sigmoid(w[f"l{i}_shortcut_read"])
                p["shortcut_norm"] = w[f"l{i}_shortcut_norm"]
                p.update(self._moe_views(f"l{i}_"))
            layers.append(p)
        self._layers = layers
        self._layer_by_id = {p["layer_idx"]: p for p in layers}
        self._readout = torch.sigmoid(w["readout"]) if self.is_last_pp else None
        if self.mtp_enabled and self.is_last_pp:
            self.mtp = {
                name: w["mtp_" + name] for name in ("enorm", "hnorm", "norm_in", "final_norm")
            }
            self.mtp["eh"] = self._matrix_view("mtp_eh")
            self.mtp.update(self._attention_views("mtp_"))
            self.mtp.update(self._moe_views("mtp_"))

    def _attention_views(self, prefix: str) -> dict:
        views = {"qkv": self._matrix_view(f"{prefix}qkv"), "o": self._matrix_view(f"{prefix}o")}
        if self.index_topk is not None:
            views["idx"] = self._matrix_view(f"{prefix}idx")
        return views

    def _moe_views(self, prefix: str) -> dict:
        w = self.w
        views = {"pre_moe_norm": w[f"{prefix}pre_moe_norm"]}
        views["placement"] = self.expert_placements.get(prefix)
        for name in (
            "router",
            "fc1_latent",
            "fc2_latent",
            "shared_up",
            "shared_down",
            "experts_up",
            "experts_down",
        ):
            views[name] = self._matrix_view(f"{prefix}{name}")
        for name in ("router_bias", "fc2_norm"):
            views[name] = w[f"{prefix}{name}"]
        # Some checkpoints keep the repeated prediction layer's experts in BF16.
        views["expert_op"] = (
            grouped_experts
            if isinstance(views["experts_up"], torch.Tensor)
            else self._grouped_experts
        )
        return views

    def _bind_cache_layout(self, md: Any) -> None:
        """Record where each attention block's KV lives in the pool, once.

        The hybrid cache manager is built after the model, so the layer
        offsets are first readable on the first forward; they are fixed for
        the engine's life. It also has to be the hybrid manager at all: a
        manager without per-layer recurrent state means the engine did not
        treat this checkpoint as a hybrid linear-attention model.
        """
        manager = md.kv_cache_manager
        assert hasattr(manager, "mamba_layer_cache"), (
            f"{type(manager).__name__} holds no recurrent state; the engine did "
            "not treat this checkpoint as a hybrid linear-attention model"
        )
        kv_layer = {
            i: manager.layer_offsets[i] for i in self.local_layer_ids if self.kinds[i] == _ATTN_MOE
        }
        # Every attention block is full (no window), so all of them address one
        # pool; the rows of GDP and MLP blocks are the manager's business.
        mapping = md.host_kv_cache_pool_mapping.tolist()
        pools = {mapping[local][0] for local in kv_layer.values()}
        assert len(pools) <= 1, f"one attention window class expected; pool ids {sorted(pools)}"
        self._kv_layer = kv_layer
        if self.index is not None:
            self.index.bind(md, next(iter(self.w.values())).device)
        self._cache_bound = True

    @staticmethod
    def _project(
        x: torch.Tensor, weight: Any, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, weight.shape[1]), dtype=out_dtype or x.dtype)
        return cublas_mm(x, weight, out_dtype=out_dtype)

    @staticmethod
    def _direct_rows(
        op: Callable[..., torch.Tensor], x: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        return op(x, *args, **kwargs)

    @staticmethod
    def _fixed_rows(
        op: Callable[..., torch.Tensor], x: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return op(x, *args, **kwargs)
        # GEMM and RMS reductions both change their reduction tree with M.
        # Keep their launch shape identical for single and co-batched tokens.
        rows_per_launch = _FIXED_LAUNCH_ROWS
        outputs = []
        for chunk in x.split(rows_per_launch):
            count = chunk.shape[0]
            if count < rows_per_launch:
                chunk = nn.functional.pad(chunk, (0, 0, 0, rows_per_launch - count))
            outputs.append(op(chunk.contiguous(), *args, **kwargs)[:count])
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def mm(
        self, x: torch.Tensor, weight: Any, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        return self._apply_rows(weight, x, out_dtype=out_dtype)

    def _norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return self._apply_rows(rms_norm, x, weight, self.eps)

    _grouped_experts = staticmethod(grouped_experts)

    @staticmethod
    def _identity_reduce(x: torch.Tensor) -> torch.Tensor:
        return x

    def _deterministic_reduce(self, x: torch.Tensor) -> torch.Tensor:
        # Fixed rank order preserves each row's reduction tree across batch sizes.
        gathered = allgather(x.contiguous(), None, self.tp_group, self.process_group)
        ranks = gathered.view(self.tp_size, *x.shape)
        total = ranks[0].float()
        for contribution in ranks[1:]:
            total = total + contribution.float()
        return total.to(x.dtype)

    def _allreduce(self, x: torch.Tensor) -> torch.Tensor:
        return allreduce(
            x.contiguous(),
            residual=None,
            norm_weight=None,
            scale=None,
            bias=None,
            op=int(AllReduceFusionOp.NONE),
            eps=0.0,
            trigger_completion_at_end=False,
            **self.allreduce_args,
        )

    def _adapted_mm(
        self,
        x: torch.Tensor,
        weight: Any,
        name: str,
        layer: int | None,
        lora_params: Any,
    ) -> torch.Tensor:
        if not lora_params:
            return self.mm(x, weight)
        return LoraLayer.forward_with_base(
            lambda: self.mm(x, weight), (self.adapters[str(layer)][name],), x, lora_params, layer
        )

    def attention(
        self,
        local_layer: int,
        p: dict[str, Any],
        x: torch.Tensor,
        step: dict[str, Any],
        md: Any,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        plan: Any = None,
        layer: int | None = None,
        lora_params: Any = None,
    ) -> torch.Tensor:
        """Store every index key and use the selected causal keys on sparse steps."""
        qkv = self.mm(x, p["qkv"])
        if lora_params:
            adapters = self.adapters[str(layer)]
            start = 0
            for name in ("q", "k", "v"):
                adapter = adapters[name]
                width = adapter.output_hidden_sizes[0]
                delta = adapter(x, lora_params, layer)
                if delta is not None:
                    qkv[:, start : start + width].add_(delta)
                start += width
        iq = None
        if plan is not None:
            iq, ik = self.mm(x, p["idx"]).split(self.index_dim, dim=-1)
            plan.store(layer, ik)
        out = self._attend(local_layer, p, qkv, iq, step, md, plan, layer)
        return tp_reduce(self._adapted_mm(out, p["o"], "o", layer, lora_params))

    @staticmethod
    def _attention_nvfp4(
        local_layer: int,
        p: dict[str, Any],
        qkv: torch.Tensor,
        iq: torch.Tensor | None,
        step: dict[str, Any],
        md: Any,
        plan: IndexPlan,
        layer: int,
    ) -> torch.Tensor:
        return plan.attend_nvfp4(layer, qkv, iq, p["kv_scales"], p["inv_kv_scales"])

    @staticmethod
    def _attention_bf16_triton(
        local_layer: int,
        p: dict[str, Any],
        qkv: torch.Tensor,
        iq: torch.Tensor | None,
        step: dict[str, Any],
        md: Any,
        plan: IndexPlan | None,
        layer: int,
    ) -> torch.Tensor:
        assert plan is not None, "SM90 BF16 sparse attention requires an IndexPlan"
        return plan.attend_bf16(layer, qkv, iq)

    def _attention_bf16(
        self,
        local_layer: int,
        p: dict[str, Any],
        qkv: torch.Tensor,
        iq: torch.Tensor | None,
        step: dict[str, Any],
        md: Any,
        plan: IndexPlan | None,
        layer: int,
    ) -> torch.Tensor:
        out = torch.empty(
            qkv.shape[0], self.heads_q * self.head_dim, dtype=qkv.dtype, device=qkv.device
        )
        args = dict(
            local_layer_idx=local_layer,
            num_heads=self.heads_q,
            num_kv_heads=self.heads_kv,
            head_size=self.head_dim,
            attention_window_size=md.max_seq_len,
            **step,
            **_CALL_CONSTANTS,
        )
        if plan is not None and plan.sparse:
            plan.attend(qkv, out, plan.select(layer, iq), args)
        else:
            thop_attention(q=qkv, output=out, **args)
        return out

    def _mlp(
        self,
        x: torch.Tensor,
        up: Any,
        down: Any,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        layer: int | None = None,
        lora_params: Any = None,
    ) -> torch.Tensor:
        h = clamped_relu2(self._adapted_mm(x, up, "up", layer, lora_params), self.clamp)
        return tp_reduce(self._adapted_mm(h, down, "down", layer, lora_params))

    def _dp_sizes(self, all_rank_num_tokens: Sequence[int], rows: int) -> list[int] | None:
        """Per-rank token counts for the attention-DP exchange, or None when
        uniform. The engine publishes them as host ints identical on every
        rank; a decode graph is captured and replayed at one batch size on
        every rank, so the ragged form never reaches a capture."""
        sizes = [int(n) for n in all_rank_num_tokens]
        assert len(sizes) == self.dp_size and sizes[self.dp_rank] == rows, (
            f"rank {self.dp_rank} holds {rows} rows; all_rank_num_tokens says {sizes}"
        )
        return None if len(set(sizes)) == 1 else sizes

    def moe(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        shared_in: torch.Tensor,
        sizes: list[int] | None,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        *,
        release_placement: bool = True,
    ) -> torch.Tensor:
        placement = p.get("placement")
        if placement is not None:
            placement.prepare()
        logits = self.mm(routed_in, p["router"], out_dtype=torch.float32)
        weights, ids = routing_weights(logits, p["router_bias"], self.topk, self.routed_scale)
        padding = get_moe_graph_padding()
        if padding is not None:
            ids = ids.masked_fill(padding[: ids.shape[0], None], -1)
        latent = self.mm(routed_in, p["fc1_latent"])
        if self.attn_dp:
            latent, ids, weights = [
                allgather(x, sizes, self.tp_group, self.process_group)
                for x in (latent, ids, weights)
            ]
        with eplb_call(placement, ids, last=release_placement) as (slot_ids, _):
            mixed = p["expert_op"](
                latent,
                slot_ids,
                weights,
                p["experts_up"],
                p["experts_down"],
                self.moe_ep_rank,
                self.clamp,
            )
        if placement is not None and release_placement:
            placement.release()
        mixed = (
            reducescatter(mixed, sizes, self.tp_group, self.process_group)
            if self.attn_dp
            else tp_reduce(mixed)
        )
        routed = self.mm(self._norm(mixed.to(latent.dtype), p["fc2_norm"]), p["fc2_latent"])
        return routed + self._mlp(shared_in, p["shared_up"], p["shared_down"], tp_reduce)

    @staticmethod
    def _blend_streams_matmul(streams: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
        return torch.matmul(factors, streams)

    def _blend_streams_ordered(self, streams: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
        blended = streams[:, 0] * factors[0]
        for idx in range(1, self.streams):
            blended = blended + streams[:, idx] * factors[idx]
        return blended

    def _read_streams(
        self, streams: torch.Tensor, factors: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return self._norm(self._blend_streams(streams, factors).to(weight.dtype), weight)

    def _norm_reads(
        self,
        streams: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        reads: Sequence[tuple[torch.Tensor, torch.Tensor]],
        read_streams: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if pending is not None:
            update, write, retain = pending
            streams = torch.addcmul(
                streams * retain[:, None], update.float()[:, None], write[:, None]
            )
        return streams, [read_streams(streams, factors, weight) for factors, weight in reads]

    def forward(
        self,
        attn_metadata: Any,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_metadata: Any = None,
        lora_params: Any = None,
    ) -> torch.Tensor:
        with self.eplb.forward_scope():
            if spec_metadata is not None:
                raise ValueError("ShortcutForCausalLM handles speculative decoding metadata.")
            rows = inputs_embeds.shape[0] if inputs_embeds is not None else input_ids.numel()
            if rows and not self._cache_bound:
                # MV2-EXCEPTION(modelcore): the runtime creates cache managers after loading;
                # their fixed layer offsets become available only at the first nonempty step.
                self._bind_cache_layout(attn_metadata)
            target = (
                self.prefill_target
                if attn_metadata.num_contexts or is_in_breakable_cuda_graph()
                else self.decode_target
            )
            prepared = target.prepare(attn_metadata, rows)
            return target.forward(input_ids, inputs_embeds, prepared, lora_params)


class Sm90ShortcutDecoder(ShortcutDecoder):
    """Shared Hopper (SM90) decoder base for BF16, MXFP8, and NVFP4 targets."""

    # Hopper lacks SM100 trtllm-gen token-sparse FMHA and native FP4 PTX conversion;
    # route BF16 sparse attention through Triton QSA and bind software NVFP4 ops at load.
    bf16_triton_kv = True
    nvfp4_kv_store = qsa_paged_kv_store_nvfp4_sm90
    nvfp4_sparse_gqa = qsa_paged_sparse_gqa_nvfp4_sm90

    def _moe_views(self, prefix: str) -> dict:
        views = super()._moe_views(prefix)
        if self.batch_invariant:
            views["expert_op"] = (
                partial(grouped_experts, mm_fn=grouped_mm_sm90)
                if isinstance(views["experts_up"], torch.Tensor)
                else partial(views["expert_op"], batch_invariant=True)
            )
        return views

    def _read_streams(
        self, streams: torch.Tensor, factors: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        # Fixed-order FP32 accumulation avoids Hopper cuBLAS batched-GEMV algorithm
        # switches across batch sizes (e.g. M=1 decode vs M>1000 mixed batches).
        mixed = streams[:, 0] * factors[0]
        for stream in range(1, streams.shape[1]):
            mixed = mixed + streams[:, stream] * factors[stream]
        return self._norm(mixed.to(weight.dtype), weight)


@dataclass(frozen=True)
class _PreparedStep:
    metadata: Any
    step: dict[str, Any] | None
    plan: IndexPlan | None
    gdp_step: GdpStep | None
    read_streams: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    tp_reduce: Callable[[torch.Tensor], torch.Tensor]
    peer_active: bool
    dp_sizes: list[int] | None


# MV2-EXCEPTION(target): prefill and decode share the same ordered block computation;
# their subclasses fix step preparation at load, so no mutable mode selects the forward.
class _DecoderTarget:
    """The ordered block computation shared by prefill and decode Targets."""

    decode: bool

    def __init__(self, core: ShortcutDecoder) -> None:
        self.core = core

    def prepare(self, metadata: Any, rows: int) -> _PreparedStep:
        """Read host step geometry and prepare sparse state before the forward."""
        core = self.core
        in_bcg = not self.decode and is_in_breakable_cuda_graph()
        if in_bcg:
            state = core._bcg_state
            assert state is not None
            return _PreparedStep(
                metadata,
                state.step,
                state.plan,
                state.gdp_step,
                core._read_streams,
                core.tp_reduce,
                core.attn_dp and any(metadata.all_rank_num_tokens),
                core._dp_sizes(metadata.all_rank_num_tokens, rows) if core.attn_dp else None,
            )
        step = attention_step_args(metadata, n_rows=rows, decode=self.decode) if rows else None
        plan = (
            core.index.plan(metadata, rows)
            if rows and core.index is not None and core.has_local_attention
            else None
        )
        read_streams, tp_reduce = core._read_streams, core.tp_reduce
        if step is not None and core.nvfp4_kv and step["predicted_tokens_per_seq"] > 1:
            # Match ordinary decode rounding before the verified candidates enter FP4 KV.
            per_candidate = partial(
                _apply_candidate_rows, step["num_ctx_tokens"], step["predicted_tokens_per_seq"]
            )
            read_streams = partial(per_candidate, read_streams)
            if core.tp_size > 1 and not core.deterministic_allreduce:
                tp_reduce = partial(per_candidate, tp_reduce)
        return _PreparedStep(
            metadata,
            step,
            plan,
            prepare_gdp_step(metadata, rows) if rows and core.has_gdp else None,
            read_streams,
            tp_reduce,
            core.attn_dp and any(metadata.all_rank_num_tokens),
            core._dp_sizes(metadata.all_rank_num_tokens, rows) if core.attn_dp else None,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        prepared: _PreparedStep,
        lora_params: Any,
    ) -> torch.Tensor:
        core = self.core
        md = prepared.metadata
        if core.is_first_pp:
            embedding = (
                nn.functional.embedding(input_ids.long(), core.w["embed"])
                if inputs_embeds is None
                else inputs_embeds
            )
            if embedding.shape[0] == 0:
                # An idle attention-DP rank still owns experts needed by its peers.
                if core.attn_dp and prepared.peer_active:
                    for p in core._layers:
                        if p["kind"] in (_ATTN_MOE, _GDP_MOE):
                            core.moe(p, embedding, embedding, prepared.dp_sizes, core.tp_reduce)
                return embedding
            streams = embedding.float()[:, None, :].expand(-1, core.streams, -1)
        else:
            rows = inputs_embeds.shape[0] if inputs_embeds is not None else input_ids.numel()
            device = next(iter(core.w.values())).device
            if rows == 0:
                return torch.empty((0, core.hidden), dtype=core.dtype, device=device)
            streams = torch.empty(
                (rows, core.streams, core.hidden), dtype=torch.float32, device=device
            )
            pp_recv_tensors([streams])

        in_bcg = not self.decode and is_in_breakable_cuda_graph()
        n_rows = streams.shape[0]
        step, plan = prepared.step, prepared.plan
        read_streams, tp_reduce = prepared.read_streams, prepared.tp_reduce
        pending = None

        for p in core._layers:
            i = p["layer_idx"]
            kind = p["kind"]
            if kind in (_GDP, _MLP):
                streams, (x,) = core._norm_reads(
                    streams, pending, ((p["res_read"], p["norm_in"]),), read_streams
                )
                if kind == _GDP:
                    if in_bcg:
                        g_buf = x.new_empty((n_rows, core.gdp_v))
                        core._bcg_gdp_break(i, x, g_buf)
                        u = tp_reduce(core.mm(g_buf, p["gdp_out"]))
                    else:
                        u = tp_reduce(
                            core.mm(
                                gdp_mixer(core, p, x, md, i, step=prepared.gdp_step), p["gdp_out"]
                            )
                        )
                else:
                    u = core._mlp(x, p["up"], p["down"], tp_reduce, i, lora_params)
                pending = (u, p["res_write"], p["res_retain"])
            else:
                # The router reads the block input, before the mixer writes.
                streams, (routed_in, x) = core._norm_reads(
                    streams,
                    pending,
                    ((p["shortcut_read"], p["shortcut_norm"]), (p["mix_read"], p["norm_in"])),
                    read_streams,
                )
                if kind == _ATTN_MOE:
                    if in_bcg:
                        u = x.new_empty((n_rows, core.hidden))
                        core._bcg_attn_break(i, x, u)
                    else:
                        u = core.attention(
                            core._kv_layer[i], p, x, step, md, tp_reduce, plan, i, lora_params
                        )
                else:
                    if in_bcg:
                        g_buf = x.new_empty((n_rows, core.gdp_v))
                        core._bcg_gdp_break(i, x, g_buf)
                        u = tp_reduce(core.mm(g_buf, p["gdp_out"]))
                    else:
                        u = tp_reduce(
                            core.mm(
                                gdp_mixer(core, p, x, md, i, step=prepared.gdp_step), p["gdp_out"]
                            )
                        )
                streams, (shared_in,) = core._norm_reads(
                    streams,
                    (u, p["mix_write"], p["mix_retain"]),
                    ((p["moe_read"], p["pre_moe_norm"]),),
                    read_streams,
                )
                u = core.moe(p, routed_in, shared_in, prepared.dp_sizes, tp_reduce)
                pending = (u, p["moe_write"], p["moe_retain"])

        if not core.is_last_pp:
            if pending is not None:
                update, write, retain = pending
                streams = torch.addcmul(
                    streams * retain[:, None], update.float()[:, None], write[:, None]
                )
            pp_send_tensors([streams.contiguous()])
            return streams[:, 0].to(core.dtype)

        _, (out,) = core._norm_reads(
            streams, pending, ((core._readout, core.w["final_norm"]),), read_streams
        )
        return out


@MoeLoadBalancer.supported(when=lambda feature: feature.mode in ("static", "online"))
@PrefillCudaGraph.supported(when=_breakable_prefill_cuda_graph, warning_if_not_support=True)
class PrefillTarget(_DecoderTarget):
    """Context or mixed context/generation step on the core's loaded weights."""

    decode = False


@MoeLoadBalancer.supported(when=lambda feature: feature.mode in ("static", "online"))
@PrefillCudaGraph.supported(when=_decode_left_uncompiled, warning_if_not_support=True)
class DecodeTarget(_DecoderTarget):
    """Generation or MTP verification step on the same loaded weights."""

    decode = True


class FixedRowsLogitsProcessor(LogitsProcessor):
    """Project logits in fixed-row output-head launches under FORCE_DETERMINISTIC=1.

    Pads 1-D and 2-D inputs to ``_FIXED_LAUNCH_ROWS`` rows per launch so the
    output-head GEMM keeps the same reduction tree regardless of batch size
    (higher-rank inputs call ``lm_head`` directly). Multi-chunk 2-D inputs
    pre-allocate a single output tensor and write each chunk into it directly,
    avoiding an intermediate concatenated BF16 tensor. Because variable chunk
    sizes would break batch invariance, this disables ``ContextLogitsPlan``;
    steps serving ``prompt_logprobs`` or ``return_context_logits`` materialize
    all prompt rows in FP32 at once without the bounded workspace or cross-rank
    OOM coordination.
    """

    def __init__(self) -> None:
        super().__init__(allow_context_logits_plan=False)

    @staticmethod
    def _project_chunk(
        lm_head: Callable[[torch.Tensor], torch.Tensor], chunk: torch.Tensor
    ) -> torch.Tensor:
        count = chunk.shape[0]
        if count < _FIXED_LAUNCH_ROWS:
            chunk = nn.functional.pad(chunk, (0, 0, 0, _FIXED_LAUNCH_ROWS - count))
        return lm_head(chunk.contiguous())[:count]

    @nvtx_range("LogitsProcessor")
    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: Callable[[torch.Tensor], torch.Tensor],
        attn_metadata: AttentionMetadata | None,
        return_context_logits: bool = False,
        *,
        keep_lm_head_dtype: bool = False,
    ) -> torch.Tensor:
        if not return_context_logits:
            if attn_metadata is not None:
                last_tokens = torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
                hidden_states = hidden_states[last_tokens]
            else:
                hidden_states = hidden_states[-1]

        if hidden_states.ndim == 2 and hidden_states.shape[0] > _FIXED_LAUNCH_ROWS:
            rows = hidden_states.shape[0]
            out: torch.Tensor | None = None
            for start in range(0, rows, _FIXED_LAUNCH_ROWS):
                chunk = hidden_states[start : start + _FIXED_LAUNCH_ROWS]
                projected = self._project_chunk(lm_head, chunk)
                if out is None:
                    out = torch.empty(
                        (rows, *projected.shape[1:]),
                        dtype=projected.dtype if keep_lm_head_dtype else torch.float32,
                        device=projected.device,
                    )
                out[start : start + chunk.shape[0]].copy_(projected)
            assert out is not None
            return out

        if hidden_states.ndim == 2 and hidden_states.shape[0] > 0:
            logits = self._project_chunk(lm_head, hidden_states)
        elif hidden_states.ndim == 1:
            logits = self._project_chunk(lm_head, hidden_states.unsqueeze(0)).squeeze(0)
        else:
            logits = lm_head(hidden_states)
        return logits if keep_lm_head_dtype else widen_logits_to_fp32(logits)


class ShortcutForCausalLM(DecoderModelForCausalLM):
    step_targets = (PrefillTarget, DecodeTarget)
    resets_recurrent_state_in_context = True

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config: Any = None) -> str:
        return "V2"

    @classmethod
    def requires_kv_cache_manager_v2(cls, pretrained_config: Any = None) -> bool:
        return True

    @staticmethod
    def get_num_mtp_layers(pretrained_config: Any) -> int | None:
        """Return 1 when prediction depths reuse one physical MTP layer."""
        num_layers = getattr(pretrained_config, "num_nextn_predict_layers", None)
        if num_layers is None:
            num_layers = getattr(pretrained_config, "mtp_num_hidden_layers", None)
        if (
            num_layers is not None
            and num_layers > 0
            and getattr(pretrained_config, "mtp_use_repeated_layer", False)
        ):
            return 1
        return None

    def __init__(self, model_config: Any) -> None:
        cfg = model_config.pretrained_config
        if not isinstance(cfg, NemotronShortcutTextConfig) and hasattr(cfg, "text_config"):
            cfg = cfg.text_config
            model_config.pretrained_config = cfg
        super().__init__(
            self.decoder_cls(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        if self.model.batch_invariant:
            self.logits_processor = FixedRowsLogitsProcessor()
            if (
                self.model.is_last_pp
                and not self.model.mtp_enabled
                and not model_config.mapping.enable_attention_dp
                and not self.lm_head.has_any_quant
            ):
                logger.warning_once(
                    "FORCE_DETERMINISTIC=1: Nemotron Shortcut projects the context logits of "
                    "a step's prompt rows at once, in FP32, without the bounded context-logits "
                    "workspace; leave room for them with kv_cache_config.free_gpu_memory_fraction.",
                    key="shortcut_deterministic_context_logits",
                )
        self.lora_owner = ShortcutLoraOwner(
            module_path="model",
            head_size=self.model.head_dim,
            attention_tp=self.model.tp_size,
        )
        self.draft_model = None
        self.spec_worker = None
        if self.model.mtp_enabled and self.model.is_last_pp:
            from tensorrt_llm._torch.speculative import (
                get_spec_worker,
                should_use_separate_draft_kv_cache,
            )

            from .mtp import DraftModel

            spec = model_config.spec_config
            self.draft_model = DraftModel(self.model, self.lm_head, self.logits_processor)
            self.spec_worker = get_spec_worker(
                spec,
                model_config,
                model_config.mapping,
                use_separate_draft_kv_cache=should_use_separate_draft_kv_cache(spec),
            )

    def set_guided_decoder(self, guided_decoder: Any) -> bool:
        return self.spec_worker is not None and self.spec_worker.set_guided_decoder(guided_decoder)

    def _prepare_bcg_step(self, md: Any) -> None:
        core = self.model
        live = int(md.num_tokens)
        if live and not core._cache_bound:
            core._bind_cache_layout(md)
        if live == 0:
            core._bcg_state = _BcgStepState(md=md, live=0, step=None, plan=None, gdp_step=None)
            return
        is_dec = md.num_contexts == 0
        core._bcg_state = _BcgStepState(
            md=md,
            live=live,
            step=attention_step_args(md, n_rows=live, decode=is_dec),
            plan=(
                core.index.plan(md, live)
                if core.index is not None and core.has_local_attention
                else None
            ),
            gdp_step=prepare_gdp_step(md, live) if core.has_gdp else None,
        )

    def forward(
        self,
        attn_metadata: Any,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        return_context_logits: bool = False,
        spec_metadata: Any = None,
        lora_params: Any = None,
        raw_input_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        in_bcg = is_in_breakable_cuda_graph()
        try:
            if in_bcg:
                self._prepare_bcg_step(attn_metadata)
            with self.model.eplb.forward_scope():
                if (
                    self.model.mtp_enabled or self.spec_worker is not None
                ) and spec_metadata is None:
                    raise ValueError("MTP requires speculative decoding metadata.")
                if (
                    not self.model.mtp_enabled
                    and self.spec_worker is None
                    and spec_metadata is not None
                ):
                    raise ValueError("ShortcutForCausalLM handles speculative decoding metadata.")
                if not self.model.is_last_pp:
                    self.model(
                        attn_metadata=attn_metadata,
                        input_ids=input_ids,
                        position_ids=position_ids,
                        inputs_embeds=inputs_embeds,
                        lora_params=lora_params,
                    )
                    return {}
                if self.spec_worker is None:
                    return super().forward(
                        attn_metadata,
                        input_ids,
                        position_ids,
                        inputs_embeds,
                        return_context_logits,
                        spec_metadata,
                        lora_params,
                        **kwargs,
                    )
                hidden = self.model(
                    attn_metadata=attn_metadata,
                    input_ids=input_ids,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    lora_params=lora_params,
                )
                if attn_metadata.padded_num_tokens is not None:
                    live = int(attn_metadata.num_tokens)
                    hidden = hidden[:live]
                    if input_ids is not None:
                        input_ids = input_ids[:live]
                    if raw_input_ids is not None:
                        raw_input_ids = raw_input_ids[:live]
                    if position_ids is not None:
                        position_ids = position_ids[..., :live]
                logits = self.logits_processor(
                    hidden[spec_metadata.gather_ids], self.lm_head, attn_metadata, True
                )
                return self.spec_worker(
                    input_ids=input_ids if input_ids is not None else raw_input_ids,
                    position_ids=position_ids,
                    hidden_states=hidden,
                    logits=logits,
                    attn_metadata=attn_metadata,
                    spec_metadata=spec_metadata,
                    draft_model=self.draft_model,
                    resource_manager=kwargs.get("resource_manager"),
                )
        finally:
            if in_bcg:
                self.model._bcg_state = None

    def load_weights(self, weights: Mapping[str, Any], *args: Any, **kwargs: Any) -> None:
        self.weight_loader(self, weights)

    def transform_weights(self) -> None:
        super().transform_weights()
        self.model.bind_eplb_slots()

    def cache_derived_state(self) -> None:
        super().cache_derived_state()
        self.model.build_layer_views()


class ShortcutSm90ForCausalLM(ShortcutForCausalLM):
    """Shared Hopper (SM90) CausalLM base reserving HBM headroom for scratch and CUDA graphs."""

    def _bind_lm_head_linear(
        self,
        project_2d: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        """Route SM90 LMHead local projection through the core's fixed-row policy at load."""
        apply_rows = self.model._apply_rows

        def _apply_linear(
            input: torch.Tensor,
            bias: torch.Tensor | None,
            lora_params: dict[str, Any] | None = None,
            layer_idx: int | None = None,
        ) -> torch.Tensor:
            del lora_params, layer_idx
            if bias is not None:
                raise ValueError("Nemotron Shortcut LMHead does not support bias.")
            orig_shape = input.shape
            x_2d = input.reshape(-1, orig_shape[-1])
            out_2d = apply_rows(project_2d, x_2d)
            return out_2d.reshape(*orig_shape[:-1], out_2d.shape[-1])

        self.lm_head.apply_linear = _apply_linear

    @classmethod
    def get_model_defaults(cls, llm_args: Any) -> dict[str, Any]:
        del llm_args
        # Leave extra HBM headroom on SM90 for activations, dequantization scratch, and graphs.
        return {"kv_cache_config": {"free_gpu_memory_fraction": 0.6}}
