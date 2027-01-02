# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed text decoder with wide residual connections, GDP and shortcut MoE."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from torch import nn

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends import AttentionMetadata

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.distributed.allreduce_helper import force_all_reduce_deterministic
from tensorrt_llm._torch.distributed.communicator import (
    Distributed,
    pp_recv_tensors,
    pp_send_tensors,
)
from tensorrt_llm._torch.distributed.ops import alltoall_helix
from tensorrt_llm._torch.modeling_v2._features import MoeLoadBalancer, PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import allreduce, allreduce_group_args
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.eplb.eplb import EplbLayer, EplbLayers, eplb_call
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
from tensorrt_llm.quantization.mode import QuantAlgo

from . import archs
from .attention_metadata import attention_step_args
from .gdp import GdpStep, _verify_conv, gdp_mixer, pack_substeps, prepare_gdp_step
from .gdp_replay import prepare_replay_weights
from .indexer import Fp8KvOps, IndexPlan, IndexState
from .kernels.dense.rms_norm import supports_row_rms_norm
from .kernels.dense.wide_residual import supports_wide_residual_reads
from .kernels.moe.router import supports_fused_router
from .lora import ShortcutLoraOwner
from .moe import _ACT_ROWS, clamped_relu2_q, grouped_experts, routing_weights
from .ops.attention.index_scores import index_scores
from .ops.attention.index_topk_rows import index_topk_rows
from .ops.attention.qsa_paged_kv_store_nvfp4 import (
    qsa_paged_kv_store_nvfp4,
    qsa_paged_kv_store_nvfp4_sm90,
)
from .ops.attention.qsa_paged_sparse_gqa_nvfp4 import (
    qsa_paged_sparse_gqa_nvfp4,
    qsa_paged_sparse_gqa_nvfp4_sm90,
)
from .ops.comm import (
    build_dep_lamport,
    build_dep_lamport_ragged,
    build_dep_lmhead_lamport,
    dep_lamport_allgather,
    dep_lamport_allgather_nvfp4,
    dep_lamport_allgather_ragged,
    dep_lamport_allgather_ragged_nvfp4,
    dep_lamport_reducescatter,
    dep_lamport_reducescatter_ragged,
    dep_lamport_reducescatter_ragged_rmsnorm,
    dep_lamport_reducescatter_ragged_rmsnorm_fp8,
    dep_lamport_reducescatter_ragged_rmsnorm_nvfp4,
    dep_lamport_reducescatter_rmsnorm,
    dep_lamport_reducescatter_rmsnorm_fp8,
    dep_lamport_reducescatter_rmsnorm_nvfp4,
    dep_lmhead_allgather_fp8,
    dep_lmhead_alltoall_transpose,
    dep_lmhead_argmax_exchange,
)
from .ops.comm.mnnvl_plain_allreduce import mnnvl_plain_allreduce
from .ops.gemm.fp8_preq import fp8_preq_projection
from .ops.gemm.grouped_mm_sm90 import grouped_mm_sm90
from .ops.moe.fused_router import fused_router
from .ops.norm.row_rms_norm import row_rms_norm
from .ops.norm.row_rms_norm_fp8 import row_rms_norm_fp8
from .ops.norm.row_rms_norm_nvfp4 import row_rms_norm_nvfp4
from .ops.residual.wide_residual_reads import wide_residual_reads
from .ops.residual.wide_residual_reads_fp8 import wide_residual_reads_fp8
from .ops.residual.wide_residual_reads_nvfp4 import wide_residual_reads_nvfp4
from .ops.residual.wide_residual_reads_nvfp4_fp8 import wide_residual_reads_nvfp4_fp8
from .ops.ssm.gdp import gdp_recurrent

# Disaggregated context-only workers size ragged DEP Lamport workspaces for longer prompt chunks.
# Default is unset (general serving); TRTLLM_DISAGG_ROLE=context is set by disaggregated launchers.
_IS_CTX_ROLE = os.environ.get("TRTLLM_DISAGG_ROLE") == "context"
_DEP_LAMPORT_UNIFORM_MAX_ROWS = 640
_DEP_LMHEAD_MAX_ROWS = 768
_DEP_LAMPORT_RAGGED_MAX_RANK = 16384 if _IS_CTX_ROLE else 8192
_DEP_LAMPORT_RAGGED_MAX_TOTAL = 65536 if _IS_CTX_ROLE else 32768
_MNNVL_AR_MAX_ROWS = 512
_MNNVL_AR_MIN_ROWS = 64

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


def embedding_ids(input_ids: torch.Tensor) -> torch.Tensor:
    """Keep int32/int64 token ids directly for CUDA embedding lookups without an int64 copy."""
    if input_ids.dtype in (torch.int32, torch.int64):
        return input_ids
    return input_ids.long()


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    wide = x.float()
    normalized = wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + eps)
    return normalized.to(x.dtype) * weight


def fused_rms_norm_q(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
    plan: Any = None,
) -> tuple[torch.Tensor, Any]:
    """Run row-wise RMSNorm and return ``(bf16_out, quantized_out_or_none)``."""
    if x.is_cuda and supports_row_rms_norm(x, weight, out=out):
        rows = x.shape[0]
        if plan is not None and plan.wants(rows):
            if plan.kind == "fp8":
                return row_rms_norm_fp8(x, weight, eps, plan.scale, out=out)
            if plan.kind == "nvfp4":
                y, q_data, q_sf = row_rms_norm_nvfp4(x, weight, eps, plan.scale, out=out)
                return y, (q_data, q_sf)
        return row_rms_norm(x, weight, eps, out=out), None
    y = rms_norm(x.to(weight.dtype), weight, eps)
    if out is not None:
        out.copy_(y)
        return out, None
    return y, None


def fused_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Run row-wise RMSNorm returning the BF16 output tensor only."""
    return fused_rms_norm_q(x, weight, eps, out=out)[0]


def add_rms_norm(
    x: torch.Tensor,
    addends: tuple[torch.Tensor, ...],
    weight: torch.Tensor,
    eps: float,
    *,
    keep_sum: bool = True,
    fused: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Sum ``x`` with ``addends``, then apply RMSNorm and return ``(sum_or_none, normed)``."""
    if fused and x.is_cuda and supports_row_rms_norm(x, weight, addends=addends):
        if keep_sum:
            normed, summed = row_rms_norm(x, weight, eps, addends=addends, keep_sum=True)
            return summed, normed
        return None, row_rms_norm(x, weight, eps, addends=addends, keep_sum=False)
    if len(addends) == 2:
        summed = x + (addends[0] + addends[1])
    else:
        summed = x
        for addend in addends:
            summed = summed + addend
    normed = fused_rms_norm(summed, weight, eps) if fused else rms_norm(summed, weight, eps)
    return (summed if keep_sum else None), normed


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
    x: torch.Tensor,
    *,
    weight: Any,
    out_dtype: torch.dtype | None = None,
    quantized: Any = None,
) -> torch.Tensor:
    if quantized is not None:
        return weight.apply(x, quantized=quantized)
    return weight.apply(x)


def _segmented_projection(
    x: torch.Tensor,
    *,
    parts: tuple[Callable[..., torch.Tensor], ...],
    out_dtype: torch.dtype | None = None,
    quantized: Any = None,
) -> torch.Tensor:
    if quantized is not None:
        return torch.cat(
            [project(x, out_dtype=out_dtype, quantized=quantized) for project in parts], dim=-1
        )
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
    #: The kernels of FP8 KV pages, or None when the decoder cannot run an FP8 KV cache.
    fp8_kv_ops: ClassVar[Fp8KvOps | None] = None
    #: Scores the BF16 index keys of a score pass, with the arguments and result of
    #: `index_scores`. Each score pass of an index plan calls it, and a plan without a score pass
    #: does not. NVFP4 index keys take `index_scores_nvfp4`. A target can bind a faster op of
    #: that contract and keeps its inputs in the domain of that op. Bind an op instance or a
    #: `functools.partial`, not a plain function.
    index_scores_op: ClassVar[Callable[..., Any]] = index_scores
    #: Keeps the top-k positions of each FP32 logits row in ascending order, with the arguments
    #: and result of `index_topk_rows`. `IndexPlan.select` calls it for each pass after it scores
    #: the keys. FP16 logits take `index_topk_rows_fp16`. The union attention of NVFP4 KV pages
    #: selects with `_run_unsorted_topk` and does not call it. The attention layers and the MTP
    #: layer share the op. A target can bind an op of that contract with a bitwise equal result,
    #: such as the SM90 op `index_topk_rows_sm90`. The target keeps the inputs in the domain of
    #: that op. Bind an op instance, not a plain function.
    index_topk_op: ClassVar[Callable[..., torch.Tensor]] = index_topk_rows
    #: Lays out a prefill step's GDP inputs as the substeps of `gdp_prefill_recurrence`, with the
    #: arguments and result of `gdp.pack_substeps`. The GDP mixer reads it only for a bound
    #: recurrence, so a layout bound alone does not change the prefill order. A target can bind a
    #: kernel with a bitwise equal result, such as the SM90 copy kernel `gdp_pack`. Bind an op
    #: instance, or a function as a staticmethod.
    gdp_prefill_pack: ClassVar[Callable[..., tuple[torch.Tensor, ...]]] = staticmethod(
        pack_substeps
    )
    #: Runs the recurrence over a prefill step's packed GDP substeps, with the arguments and result
    #: of `gdp_recurrent`. Bind an op instance or a `functools.partial`, not a plain function. Where
    #: the cuDNN chunked kernel does not run, the GDP mixer calls a bound recurrence in place of
    #: the ordered kernel. The target keeps the inputs in the domain of the op: the mixer passes
    #: an FP32 state. A target can bind the SM90 op `gdp_chunk_prefill`, which computes long steps
    #: in chunked form and rounds differently, once its own accuracy runs pass. Under
    #: FORCE_DETERMINISTIC=1 the constructor keeps `gdp_recurrent`.
    gdp_prefill_recurrence: Callable[..., torch.Tensor] = gdp_recurrent
    #: Convolves the candidates of an MTP verify step, with the arguments and result of
    #: `gdp._verify_conv`. The GDP mixer calls it only when `tokens_per_decode > 1`. Plain decode
    #: rows take `causal_conv_update`, and prefill rows take the prefill convolution. The default
    #: calls the C++ convolution once per candidate position. A target can bind an op of that
    #: contract with a bitwise equal result, such as the SM90 op `causal_conv_verify`. That op
    #: convolves every candidate in one launch. The target keeps the inputs in the domain of that
    #: op. Bind an op instance, or a function as a staticmethod.
    gdp_verify_conv: ClassVar[Callable[..., torch.Tensor]] = staticmethod(_verify_conv)

    def __init__(self, model_config: Any) -> None:
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        mapping = model_config.mapping
        self._mapping = mapping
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
        if self.batch_invariant:
            # The chunked recurrence picks its kernel by the rows of the whole step. A request's
            # GDP state would then depend on the requests batched with it.
            self.gdp_prefill_recurrence = gdp_recurrent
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
        quant_config = model_config.quant_config
        self.fp8_kv = quant_config is not None and quant_config.quant_mode.has_fp8_kv_cache()
        if self.fp8_kv and self.fp8_kv_ops is None:
            raise ValueError(f"{type(self).__name__} binds no kernels for an FP8 KV cache.")
        if self.fp8_kv and cfg.index_topk is None:
            raise ValueError(
                "An FP8 KV cache keeps its scales in the index-key pages and requires index_topk."
            )
        self._attend = (
            self._attention_nvfp4
            if self.nvfp4_kv
            else self._attention_fp8
            if self.fp8_kv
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
        self._dep_lam: Any = None
        self._dep_lam_rag: Any = None
        self._moe_stream: torch.cuda.Stream | None = None
        self._fork_evs: list[torch.cuda.Event] = []
        self._join_evs: list[torch.cuda.Event] = []
        self._ar1_evs: list[torch.cuda.Event] = []
        self._ar2_evs: list[torch.cuda.Event] = []
        self._mnnvl_ar: tuple[Any, ...] | None = None
        self._on_bind_cache_layout: Callable[..., None] | None = None
        self.kinds = list(cfg.block_types)
        self.num_layers = len(self.kinds)
        self.local_layer_ids = list(mapping.pp_layers(self.num_layers))
        self.has_gdp = any(self.kinds[i] in (_GDP, _GDP_MOE) for i in self.local_layer_ids)
        spec = getattr(model_config, "spec_config", None)
        self.mtp_enabled = spec is not None and spec.spec_dec_mode.is_mtp_eagle_one_model()
        raw_max_tokens = getattr(model_config, "max_num_tokens", None)
        self._max_num_tokens: int | None = (
            int(raw_max_tokens) if raw_max_tokens is not None and int(raw_max_tokens) > 0 else None
        )
        raw_max_batch = getattr(model_config, "max_batch_size", None)
        self._max_batch_size: int | None = (
            int(raw_max_batch) if raw_max_batch is not None and int(raw_max_batch) > 0 else None
        )
        self._max_draft_len: int = (
            max(
                int(getattr(spec, "max_draft_len", 0) or 0),
                int(getattr(spec, "max_total_draft_tokens", 0) or 0),
            )
            if spec is not None
            else 0
        )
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
        self.moe_ep_size = ep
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
        self.supports_prefill_cuda_graph = (
            not self.batch_invariant and not self.eplb._online and model_config.lora_config is None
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
                heads_per_kv=self.heads_q // self.heads_kv,
                kv_heads=self.heads_kv,
                head_dim=self.head_dim,
                mapping=mapping,
                bf16_triton_kv=self.bf16_triton_kv,
                nvfp4_kv_store=self.nvfp4_kv_store,
                nvfp4_sparse_gqa=self.nvfp4_sparse_gqa,
                fp8_kv_ops=self.fp8_kv_ops if self.fp8_kv else None,
                index_scores_op=self.index_scores_op,
                index_topk_op=self.index_topk_op,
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
        self._kv_layer: dict[int, int] = {}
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
        def _bcg_gdp_break(layer_idx: int, proj: torch.Tensor, out_buf: torch.Tensor) -> None:
            bcg = self._bcg_state
            assert bcg is not None, "Breakable CUDA graph replay requires _prepare_bcg_step."
            live = bcg.live
            if live == 0:
                out_buf.zero_()
                return
            p = self._layer_by_id[layer_idx]
            out_live = self._gdp_mixer(
                p,
                proj[:live],
                bcg.md,
                layer_idx,
                bcg.gdp_step,
                projection=proj[:live],
                out_buf=out_buf[:live],
            )
            if out_live.data_ptr() != out_buf[:live].data_ptr():
                out_buf[:live].copy_(out_live)
            if live < out_buf.shape[0]:
                out_buf[live:].zero_()

        @eager_on_graph
        def _bcg_attn_break(
            layer_idx: int, qkv: torch.Tensor, iq_ik: torch.Tensor, out_buf: torch.Tensor
        ) -> None:
            bcg = self._bcg_state
            assert bcg is not None, "Breakable CUDA graph replay requires _prepare_bcg_step."
            live = bcg.live
            if live == 0:
                out_buf.zero_()
                return
            p = self._layer_by_id[layer_idx]
            qkv_live = qkv[:live]
            plan = bcg.plan
            iq = None
            if plan is not None:
                iq, ik = iq_ik[:live].split(self.index_dim, dim=-1)
                plan.store(layer_idx, ik)
            out_live, _ = self._attend(
                self._kv_layer[layer_idx],
                p,
                qkv_live,
                iq,
                bcg.step,
                bcg.md,
                plan,
                layer_idx,
                return_quantized=False,
            )
            out_buf[:live].copy_(out_live)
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

    def _quant_plan(self, *consumers: Any) -> Any:
        """Return a producer QuantPlan when consumers share one quantized format; None here."""
        return None

    def _add_quant_plans(self, p: dict[str, Any]) -> None:
        """Attach producer-side quantization plans once after loading layer views."""
        kind = p["kind"]
        if kind in (_GDP, _GDP_MOE):
            p["plan_x"] = self._quant_plan(p["gdp_in"])
        elif kind == _MLP:
            p["plan_x"] = self._quant_plan(p["up"])
            p["plan_down"] = self._quant_plan(p["down"])
        elif kind == _ATTN_MOE:
            p["plan_x"] = self._quant_plan(p["qkv"], p.get("idx"))
            p["plan_o"] = self._quant_plan(p["o"])
        if kind in (_ATTN_MOE, _GDP_MOE):
            # The router reads the BF16 rows while fc1_latent consumes the quantized rows.
            p["plan_routed"] = self._quant_plan(p["fc1_latent"])
            p["plan_shared"] = self._quant_plan(p["shared_up"])
            p["plan_shared_down"] = self._quant_plan(p["shared_down"])
            p["plan_fc2"] = self._quant_plan(p["fc2_latent"])

    def build_layer_views(self) -> None:
        """Build matrix views, replay tables, quant plans, and FP32 stream factors."""
        w = self.w
        layers = []
        for i in self.local_layer_ids:
            kind = self.kinds[i]
            p: dict[str, Any] = {"layer_idx": i, "kind": kind, "norm_in": w[f"l{i}_norm_in"]}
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
                prepare_replay_weights(p, self.gdp_g_clamp_value)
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
        for p in layers:
            self._add_quant_plans(p)
        self._layers = layers
        self._layer_by_id = {p["layer_idx"]: p for p in layers}
        self._readout = torch.sigmoid(w["readout"]) if self.is_last_pp else None
        if self.mtp_enabled and self.is_last_pp:
            self.mtp = {
                name: w["mtp_" + name] for name in ("enorm", "hnorm", "norm_in", "final_norm")
            }
            self.mtp["kind"] = _ATTN_MOE
            self.mtp["eh"] = self._matrix_view("mtp_eh")
            self.mtp["plan_eh"] = self._quant_plan(self.mtp["eh"])
            self.mtp.update(self._attention_views("mtp_"))
            self.mtp.update(self._moe_views("mtp_"))
            self._add_quant_plans(self.mtp)
        moe_views = [p for p in self._layers if "use_nvfp4_ag" in p]
        if self.mtp_enabled and self.is_last_pp and "use_nvfp4_ag" in self.mtp:
            moe_views.append(self.mtp)
        self._agree_dep_nvfp4_ag(moe_views)

    def _agree_dep_nvfp4_ag(self, moe_views: list[dict[str, Any]]) -> None:
        """Keep DEP NVFP4 all-gather only where every DP/EP rank shares one exact input scale."""
        if not (self.attn_dp and self.dp_size > 1 and self._mapping is not None and moe_views):
            return
        local_meta: list[tuple[bool, int]] = []
        for p in moe_views:
            if p["use_nvfp4_ag"]:
                bits = int(
                    p["up_inv_scale_1"]
                    .detach()
                    .reshape(1)
                    .to(torch.float32)
                    .cpu()
                    .view(torch.int32)
                    .item()
                )
                local_meta.append((True, bits))
            else:
                local_meta.append((False, 0))
        all_ranks = Distributed.get(self._mapping).tp_allgather(local_meta)
        for idx, p in enumerate(moe_views):
            if not p["use_nvfp4_ag"]:
                continue
            ref = local_meta[idx]
            if not all(
                rank_meta[idx][0] and rank_meta[idx][1] == ref[1] for rank_meta in all_ranks
            ):
                p["use_nvfp4_ag"] = False
                p["up_inv_scale_1"] = None

    def _attention_views(self, prefix: str) -> dict[str, Any]:
        views = {"qkv": self._matrix_view(f"{prefix}qkv"), "o": self._matrix_view(f"{prefix}o")}
        if self.index_topk is not None:
            views["idx"] = self._matrix_view(f"{prefix}idx")
        return views

    def _moe_views(self, prefix: str) -> dict[str, Any]:
        w = self.w
        views: dict[str, Any] = {"pre_moe_norm": w[f"{prefix}pre_moe_norm"]}
        placement = self.expert_placements.get(prefix)
        views["placement"] = placement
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
        router_param = w.get(f"{prefix}router")
        views["router_w"] = (
            router_param.t()
            if isinstance(router_param, torch.Tensor) and router_param.ndim == 2
            else None
        )
        for name in ("router_bias", "fc2_norm"):
            views[name] = w[f"{prefix}{name}"]
        up = views["experts_up"]
        # Some checkpoints keep the repeated prediction layer's experts in BF16.
        views["expert_op"] = (
            grouped_experts if isinstance(up, torch.Tensor) else self._grouped_experts
        )
        is_nvfp4_experts = not isinstance(up, torch.Tensor) and hasattr(up, "uniform_input_scale")
        online_eplb = placement is not None and placement.online
        use_nvfp4_ag = (
            is_nvfp4_experts
            and not isinstance(self, Sm90ShortcutDecoder)
            and not self.batch_invariant
            and not online_eplb
            and bool(getattr(up, "uniform_input_scale", False))
            and bool(getattr(views["experts_down"], "uniform_input_scale", False))
            and self.latent % 64 == 0
        )
        views["use_nvfp4_ag"] = use_nvfp4_ag
        views["up_inv_scale_1"] = up.inverse_input_scale[:1] if use_nvfp4_ag else None
        return views

    def _dep_lamport_row_cap(self, md: Any) -> int | None:
        """Return the per-rank padded forward row capacity (including verification rows), or None."""
        caps: list[int] = []
        for val in (getattr(self, "_max_num_tokens", None), getattr(md, "max_num_tokens", None)):
            if val is not None and int(val) > 0:
                caps.append(int(val))
        draft_len = int(getattr(self, "_max_draft_len", 0) or 0)
        for val in (getattr(self, "_max_batch_size", None), getattr(md, "max_num_requests", None)):
            if val is not None and int(val) > 0:
                caps.append(int(val) * (1 + draft_len))
        return max(caps) if caps else None

    def _bind_cache_layout(self, md: Any) -> None:
        """Record attention KV offsets and allocate DEP/MNNVL/overlap workspaces once."""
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
        dev = next(iter(self.w.values())).device
        if self.index is not None:
            self.index.bind(md, dev)
        sm100_103 = not isinstance(self, Sm90ShortcutDecoder) and archs.is_sm100_or_sm103(dev)
        row_cap = self._dep_lamport_row_cap(md)
        if sm100_103 and self.attn_dp and not self.batch_invariant and self._dep_lam is None:
            uniform_rows = (
                _DEP_LAMPORT_UNIFORM_MAX_ROWS
                if row_cap is None
                else min(_DEP_LAMPORT_UNIFORM_MAX_ROWS, row_cap)
            )
            rag_rank_rows = (
                _DEP_LAMPORT_RAGGED_MAX_RANK
                if row_cap is None
                else min(_DEP_LAMPORT_RAGGED_MAX_RANK, row_cap)
            )
            rag_total_rows = min(_DEP_LAMPORT_RAGGED_MAX_TOTAL, self.dp_size * rag_rank_rows)
            self._dep_lam = build_dep_lamport(
                self._mapping, self.latent, self.topk, max_rows=uniform_rows, device=dev
            )
            self._dep_lam_rag = build_dep_lamport_ragged(
                self._mapping,
                self.latent,
                self.topk,
                max_rank_rows=rag_rank_rows,
                max_total_rows=rag_total_rows,
                device=dev,
            )
        if (
            sm100_103
            and self.attn_dp
            and not self.batch_invariant
            and self._on_bind_cache_layout is not None
        ):
            head_rows = (
                _DEP_LMHEAD_MAX_ROWS if row_cap is None else min(_DEP_LMHEAD_MAX_ROWS, row_cap)
            )
            self._on_bind_cache_layout(dev, max_rows=head_rows)
        if dev.type == "cuda" and not self.batch_invariant and self._moe_stream is None:
            n_layers = self.num_layers
            self._moe_stream = torch.cuda.Stream(device=dev)
            self._fork_evs = [torch.cuda.Event() for _ in range(n_layers)]
            self._join_evs = [torch.cuda.Event() for _ in range(n_layers)]
            self._ar1_evs = [torch.cuda.Event() for _ in range(n_layers)]
            self._ar2_evs = [torch.cuda.Event() for _ in range(n_layers)]
            logger.info(
                f"Nemotron Shortcut dual-stream MoE/mixer overlap active "
                f"(layers={n_layers}, attn_dp={self.attn_dp}, stage2_tp={not self.attn_dp})"
            )
        ar_strategy = getattr(self, "allreduce_args", {}).get("strategy")
        mnnvl_ar_allowed = ar_strategy in (
            None,
            AllReduceStrategy.AUTO,
            int(AllReduceStrategy.AUTO),
        )
        if (
            sm100_103
            and self.tp_size > 1
            and self._mapping is not None
            and not self.batch_invariant
            and not self.deterministic_allreduce
            and mnnvl_ar_allowed
            and self._mnnvl_ar is None
        ):
            mnnvl_ar = None
            try:
                from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import (
                    mnnvl_workspace_args,
                    workspace_bytes,
                )

                max_rows = _MNNVL_AR_MAX_ROWS
                min_rows = _MNNVL_AR_MIN_ROWS
                ws = mnnvl_workspace_args(
                    self._mapping, max_rows=max_rows, hidden=self.hidden, dtype=torch.bfloat16
                )
                have_bytes = ws["comm_buffer"].shape[-1] * ws["comm_buffer"].element_size()
                mnnvl_ar = (
                    ws["comm_buffer"],
                    ws["buffer_flags"],
                    ws["world"],
                    min_rows,
                    max_rows,
                    have_bytes,
                    workspace_bytes,
                )
            except (RuntimeError, ValueError, OSError) as error:
                logger.warning(
                    f"Nemotron Shortcut MNNVL AllReduce init disabled "
                    f"({type(error).__name__}: {error})"
                )
            ok = mnnvl_ar is not None
            if all(Distributed.get(self._mapping).tp_allgather(ok)) and mnnvl_ar is not None:
                self._mnnvl_ar = mnnvl_ar
                logger.info(
                    f"Nemotron Shortcut MNNVL BF16 AllReduce active: TP{mnnvl_ar[2]} "
                    f"rows=[{mnnvl_ar[3]}, {mnnvl_ar[4]}], buffer={mnnvl_ar[5] // (1 << 20)} MiB"
                )
            elif ok:
                logger.warning(
                    "Nemotron Shortcut MNNVL AllReduce disabled because another TP rank failed init"
                )
        self._cache_bound = True

    @staticmethod
    def _project(
        x: torch.Tensor,
        weight: Any,
        *,
        out_dtype: torch.dtype | None = None,
        quantized: Any = None,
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
        self,
        x: torch.Tensor,
        weight: Any,
        *,
        out_dtype: torch.dtype | None = None,
        quantized: Any = None,
    ) -> torch.Tensor:
        if quantized is not None:
            return self._apply_rows(weight, x, out_dtype=out_dtype, quantized=quantized)
        return self._apply_rows(weight, x, out_dtype=out_dtype)

    def _norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        norm = rms_norm if self.batch_invariant else fused_rms_norm
        return self._apply_rows(norm, x, weight, self.eps)

    def _norm_rounded_q(
        self, x: torch.Tensor, weight: torch.Tensor, plan: Any = None
    ) -> tuple[torch.Tensor, Any]:
        """Run RMSNorm on FP32/BF16 rows and optionally return quantized outputs for ``plan``."""
        if self.batch_invariant:
            return self._norm(x.to(weight.dtype), weight), None
        return fused_rms_norm_q(x, weight, self.eps, plan=plan)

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
        x = x.contiguous()
        if (
            self._mnnvl_ar is not None
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and x.shape[1] == self.hidden
            and self._mnnvl_ar[3] <= x.shape[0] <= self._mnnvl_ar[4]
            and self._mnnvl_ar[6](x.shape[0], x.shape[1], self._mnnvl_ar[2], x.dtype)
            <= self._mnnvl_ar[5]
        ):
            return mnnvl_plain_allreduce(x, self._mnnvl_ar[0], self._mnnvl_ar[1], self._mnnvl_ar[2])
        return allreduce(
            x,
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
        *,
        quantized: Any = None,
    ) -> torch.Tensor:
        if not lora_params:
            return self.mm(x, weight, quantized=quantized)
        return LoraLayer.forward_with_base(
            lambda: self.mm(x, weight, quantized=quantized),
            (self.adapters[str(layer)][name],),
            x,
            lora_params,
            layer,
        )

    def _gdp_mixer(
        self,
        p: Mapping[str, Any],
        x: torch.Tensor,
        md: Any,
        layer_idx: int,
        step: GdpStep | None,
        *,
        projection: torch.Tensor | None = None,
        out_buf: torch.Tensor | None = None,
        x_q: Any = None,
    ) -> torch.Tensor:
        """Mix the T rows ``x`` through GDP block ``layer_idx``; returns [T, gdp_v] in ``x.dtype``.

        The Targets call it for each GDP block of each step, with the [T, hidden] block input as
        ``x``. The GDP break of the breakable CUDA graph passes the projected live rows as ``x``
        and as ``projection``. The mixer also advances the block's convolution and recurrent
        state in the cache. A target's decoder can override it, for example to run a fused kernel
        on decode steps and call super() on prefill steps. The override calls super() for each
        step outside the domain of its kernel. The Targets also call it inside CUDA graph
        capture, so an override keeps the shapes and dtypes of gdp_mixer. The default is
        gdp_mixer with the same arguments. A given ``projection`` replaces the input projection
        of ``x``, ``out_buf`` receives the output, and ``x_q`` is the quantized form of ``x``.
        """
        return gdp_mixer(
            self,
            p,
            x,
            md,
            layer_idx,
            step=step,
            projection=projection,
            out_buf=out_buf,
            x_q=x_q,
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
        *,
        x_q: Any = None,
    ) -> torch.Tensor:
        """Store every index key and use the selected causal keys on sparse steps."""
        qkv = self.mm(x, p["qkv"], quantized=x_q)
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
            iq, ik = self.mm(x, p["idx"], quantized=x_q).split(self.index_dim, dim=-1)
            plan.store(layer, ik)
        out, out_q = self._attend(local_layer, p, qkv, iq, step, md, plan, layer)
        return tp_reduce(self._adapted_mm(out, p["o"], "o", layer, lora_params, quantized=out_q))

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
        *,
        return_quantized: bool = True,
    ) -> tuple[torch.Tensor, Any]:
        return plan.attend_nvfp4(
            layer,
            qkv,
            iq,
            p["kv_scales"],
            p["inv_kv_scales"],
            plan_o=p.get("plan_o") if return_quantized else None,
            return_quantized=True,
        )

    @staticmethod
    def _attention_fp8(
        local_layer: int,
        p: dict[str, Any],
        qkv: torch.Tensor,
        iq: torch.Tensor | None,
        step: dict[str, Any],
        md: Any,
        plan: IndexPlan,
        layer: int,
        *,
        return_quantized: bool = True,
    ) -> tuple[torch.Tensor, None]:
        del return_quantized
        return plan.attend_fp8(layer, qkv, iq), None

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
        *,
        return_quantized: bool = True,
    ) -> tuple[torch.Tensor, None]:
        del return_quantized
        assert plan is not None, "SM90 BF16 sparse attention requires an IndexPlan"
        return plan.attend_bf16(layer, qkv, iq), None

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
        *,
        return_quantized: bool = True,
    ) -> tuple[torch.Tensor, None]:
        del return_quantized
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
        return out, None

    def _mlp(
        self,
        x: torch.Tensor,
        up: Any,
        down: Any,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        layer: int | None = None,
        lora_params: Any = None,
        *,
        x_q: Any = None,
        plan_down: Any = None,
    ) -> torch.Tensor:
        h, h_q = clamped_relu2_q(
            self._adapted_mm(x, up, "up", layer, lora_params, quantized=x_q),
            self.clamp,
            plan_down,
        )
        return tp_reduce(self._adapted_mm(h, down, "down", layer, lora_params, quantized=h_q))

    def _dp_sizes(self, all_rank_num_tokens: Sequence[int], rows: int) -> list[int] | None:
        """Per-rank token counts for the attention-DP exchange, or None when uniform."""
        sizes = [int(n) for n in all_rank_num_tokens]
        assert len(sizes) == self.dp_size and sizes[self.dp_rank] == rows, (
            f"rank {self.dp_rank} holds {rows} rows; all_rank_num_tokens says {sizes}"
        )
        return None if len(set(sizes)) == 1 else sizes

    def _route(self, x: torch.Tensor, p: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute top-k expert weights and indices for ``x``."""
        router_w = p.get("router_w")
        if (
            not self.batch_invariant
            and router_w is not None
            and x.is_cuda
            and supports_fused_router(x, router_w, p["router_bias"], self.topk)
        ):
            weights, ids = fused_router(x, router_w, p["router_bias"], self.topk, self.routed_scale)
        else:
            logits = self.mm(x, p["router"], out_dtype=torch.float32)
            weights, ids = routing_weights(logits, p["router_bias"], self.topk, self.routed_scale)
        # Drop padded graph rows from expert routing before attention-DP gather.
        padding = get_moe_graph_padding()
        if padding is not None:
            ids = torch.where(padding[: ids.shape[0], None], -1, ids)
        return weights, ids

    @staticmethod
    def _record_quant_stream(x: torch.Tensor, x_q: Any, stream: torch.cuda.Stream) -> None:
        x.record_stream(stream)
        if isinstance(x_q, torch.Tensor):
            x_q.record_stream(stream)
        elif isinstance(x_q, tuple):
            for t in x_q:
                if isinstance(t, torch.Tensor):
                    t.record_stream(stream)

    def _call_experts(
        self,
        p: Mapping[str, Any],
        latent: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        *,
        x_fp4: tuple[torch.Tensor, torch.Tensor] | None = None,
        release_placement: bool = True,
    ) -> torch.Tensor:
        placement = p.get("placement")
        if placement is not None:
            placement.prepare()
        kwargs: dict[str, Any] = {}
        if x_fp4 is not None:
            kwargs["x_fp4"] = x_fp4
        with eplb_call(placement, ids, last=release_placement) as (slot_ids, _):
            mixed = p["expert_op"](
                latent,
                slot_ids,
                weights,
                p["experts_up"],
                p["experts_down"],
                self.moe_ep_rank,
                self.clamp,
                **kwargs,
            )
        if placement is not None and release_placement:
            placement.release()
        return mixed

    def _dep_rs_norm_q(
        self,
        mixed: torch.Tensor,
        norm_weight: torch.Tensor,
        plan: Any,
        *,
        rag_sizes: list[int] | None = None,
    ) -> tuple[torch.Tensor, Any]:
        """Dispatch fused DEP Lamport reduce-scatter + RMSNorm (+ optional FP8/NVFP4 quant)."""
        rows = rag_sizes[self.dp_rank] if rag_sizes is not None else mixed.shape[0] // self.dp_size
        want_plan = plan is not None and plan.wants(rows)
        if rag_sizes is not None:
            lam = self._dep_lam_rag
            wire_bf16 = sum(rag_sizes) > 1024
            if want_plan and plan.kind == "fp8":
                return dep_lamport_reducescatter_ragged_rmsnorm_fp8(
                    mixed,
                    rag_sizes,
                    norm_weight,
                    self.eps,
                    plan.scale,
                    lam,
                    wire_bf16=wire_bf16,
                )
            if want_plan and plan.kind == "nvfp4":
                y, q_data, q_sf = dep_lamport_reducescatter_ragged_rmsnorm_nvfp4(
                    mixed,
                    rag_sizes,
                    norm_weight,
                    self.eps,
                    plan.scale,
                    lam,
                    wire_bf16=wire_bf16,
                )
                return y, (q_data, q_sf)
            return (
                dep_lamport_reducescatter_ragged_rmsnorm(
                    mixed, rag_sizes, norm_weight, self.eps, lam, wire_bf16=wire_bf16
                ),
                None,
            )
        lam = self._dep_lam
        if want_plan and plan.kind == "fp8":
            return dep_lamport_reducescatter_rmsnorm_fp8(
                mixed, norm_weight, self.eps, plan.scale, lam
            )
        if want_plan and plan.kind == "nvfp4":
            y, q_data, q_sf = dep_lamport_reducescatter_rmsnorm_nvfp4(
                mixed, norm_weight, self.eps, plan.scale, lam
            )
            return y, (q_data, q_sf)
        return dep_lamport_reducescatter_rmsnorm(mixed, norm_weight, self.eps, lam), None

    def _moe_routed_dep_lamport(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        routed_q: Any = None,
        *,
        release_placement: bool = True,
    ) -> torch.Tensor:
        """DEP routed MoE branch using uniform packed Lamport AG/RS (safe on side stream)."""
        weights, ids = self._route(routed_in, p)
        latent = self.mm(routed_in, p["fc1_latent"], quantized=routed_q)
        x_fp4 = None
        if p["use_nvfp4_ag"]:
            x_q, x_sf, ids, weights = dep_lamport_allgather_nvfp4(
                latent, p["up_inv_scale_1"], ids, weights, self._dep_lam
            )
            x_fp4 = (x_q, x_sf)
        else:
            latent, ids, weights = dep_lamport_allgather(latent, ids, weights, self._dep_lam)
        mixed = self._call_experts(
            p, latent, ids, weights, x_fp4=x_fp4, release_placement=release_placement
        )
        if mixed.dtype == torch.float32:
            if not self.batch_invariant and self._dep_lam.latent % 64 == 0:
                fc2_in, fc2_q = self._dep_rs_norm_q(mixed, p["fc2_norm"], p.get("plan_fc2"))
                return self.mm(fc2_in, p["fc2_latent"], quantized=fc2_q)
            mixed = dep_lamport_reducescatter(mixed, self._dep_lam)
        else:
            mixed = reducescatter(mixed, None, self.tp_group, self.process_group)
        fc2_in, fc2_q = self._norm_rounded_q(mixed, p["fc2_norm"], p.get("plan_fc2"))
        return self.mm(fc2_in, p["fc2_latent"], quantized=fc2_q)

    def _moe_routed_dep_nccl(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        sizes: list[int] | None,
        rag_sizes: list[int] | None = None,
        routed_q: Any = None,
        *,
        release_placement: bool = True,
    ) -> torch.Tensor:
        """DEP routed MoE branch for ragged/large steps using ragged Lamport or NCCL."""
        weights, ids = self._route(routed_in, p)
        latent = self.mm(routed_in, p["fc1_latent"], quantized=routed_q)
        x_fp4 = None
        if rag_sizes is not None:
            if p["use_nvfp4_ag"] and self._dep_lam_rag.latent % 64 == 0 and ids.shape[1] <= 32:
                x_q, x_sf, ids, weights = dep_lamport_allgather_ragged_nvfp4(
                    latent, p["up_inv_scale_1"], ids, weights, rag_sizes, self._dep_lam_rag
                )
                x_fp4 = (x_q, x_sf)
            else:
                latent, ids, weights = dep_lamport_allgather_ragged(
                    latent, ids, weights, rag_sizes, self._dep_lam_rag
                )
        else:
            latent, ids, weights = [
                allgather(t, sizes, self.tp_group, self.process_group)
                for t in (latent, ids, weights)
            ]
        mixed = self._call_experts(
            p, latent, ids, weights, x_fp4=x_fp4, release_placement=release_placement
        )
        if (
            rag_sizes is not None
            and mixed.dtype == torch.float32
            and self._dep_lam_rag is not None
            and self._dep_lam_rag.fits_rs_sizes(rag_sizes)
        ):
            if not self.batch_invariant and self._dep_lam_rag.latent % 64 == 0:
                fc2_in, fc2_q = self._dep_rs_norm_q(
                    mixed, p["fc2_norm"], p.get("plan_fc2"), rag_sizes=rag_sizes
                )
                return self.mm(fc2_in, p["fc2_latent"], quantized=fc2_q)
            mixed = dep_lamport_reducescatter_ragged(mixed, rag_sizes, self._dep_lam_rag)
        else:
            mixed = reducescatter(mixed, sizes, self.tp_group, self.process_group)
        fc2_in, fc2_q = self._norm_rounded_q(mixed, p["fc2_norm"], p.get("plan_fc2"))
        return self.mm(fc2_in, p["fc2_latent"], quantized=fc2_q)

    def _moe_routed_tp_local(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        routed_q: Any = None,
        *,
        release_placement: bool = True,
    ) -> torch.Tensor:
        """TP local routed MoE branch up to the pre-allreduce FP32 partial (safe on side stream)."""
        weights, ids = self._route(routed_in, p)
        latent = self.mm(routed_in, p["fc1_latent"], quantized=routed_q)
        return self._call_experts(p, latent, ids, weights, release_placement=release_placement)

    def moe(
        self,
        p: Mapping[str, Any],
        routed_in: torch.Tensor,
        shared_in: torch.Tensor,
        sizes: list[int] | None,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        *,
        routed_q: Any = None,
        shared_q: Any = None,
        release_placement: bool = True,
        split_output: bool = False,
    ) -> Any:
        """Run routed plus shared experts; ``split_output`` returns ``(routed, shared)``."""
        weights, ids = self._route(routed_in, p)
        latent = self.mm(routed_in, p["fc1_latent"], quantized=routed_q)
        use_dep_lamport = False
        x_fp4 = None
        cand_sizes = (
            (sizes if sizes is not None else [latent.shape[0]] * self.dp_size)
            if self.attn_dp
            else None
        )
        if self.attn_dp:
            if (
                self._dep_lam is not None
                and sizes is None
                and self._dep_lam.fits_rows(latent.shape[0])
            ):
                if p["use_nvfp4_ag"]:
                    x_q, x_sf, ids, weights = dep_lamport_allgather_nvfp4(
                        latent, p["up_inv_scale_1"], ids, weights, self._dep_lam
                    )
                    x_fp4 = (x_q, x_sf)
                else:
                    latent, ids, weights = dep_lamport_allgather(
                        latent, ids, weights, self._dep_lam
                    )
                use_dep_lamport = True
            elif (
                self._dep_lam_rag is not None
                and cand_sizes is not None
                and self._dep_lam_rag.fits_sizes(cand_sizes)
            ):
                if p["use_nvfp4_ag"] and self._dep_lam_rag.latent % 64 == 0 and ids.shape[1] <= 32:
                    x_q, x_sf, ids, weights = dep_lamport_allgather_ragged_nvfp4(
                        latent, p["up_inv_scale_1"], ids, weights, cand_sizes, self._dep_lam_rag
                    )
                    x_fp4 = (x_q, x_sf)
                else:
                    latent, ids, weights = dep_lamport_allgather_ragged(
                        latent, ids, weights, cand_sizes, self._dep_lam_rag
                    )
            else:
                latent, ids, weights = [
                    allgather(x, sizes, self.tp_group, self.process_group)
                    for x in (latent, ids, weights)
                ]
        mixed = self._call_experts(
            p, latent, ids, weights, x_fp4=x_fp4, release_placement=release_placement
        )
        fc2_in, fc2_q = None, None
        if use_dep_lamport and mixed.dtype == torch.float32:
            if not self.batch_invariant and self._dep_lam.latent % 64 == 0:
                fc2_in, fc2_q = self._dep_rs_norm_q(mixed, p["fc2_norm"], p.get("plan_fc2"))
            else:
                mixed = dep_lamport_reducescatter(mixed, self._dep_lam)
        elif self.attn_dp:
            if (
                mixed.dtype == torch.float32
                and self._dep_lam_rag is not None
                and cand_sizes is not None
                and self._dep_lam_rag.fits_rs_sizes(cand_sizes)
            ):
                if not self.batch_invariant and self._dep_lam_rag.latent % 64 == 0:
                    fc2_in, fc2_q = self._dep_rs_norm_q(
                        mixed, p["fc2_norm"], p.get("plan_fc2"), rag_sizes=cand_sizes
                    )
                else:
                    mixed = dep_lamport_reducescatter_ragged(mixed, cand_sizes, self._dep_lam_rag)
            else:
                mixed = reducescatter(mixed, sizes, self.tp_group, self.process_group)
        else:
            mixed = tp_reduce(mixed)
        if fc2_in is None:
            fc2_in, fc2_q = self._norm_rounded_q(mixed, p["fc2_norm"], p.get("plan_fc2"))
        routed = self.mm(fc2_in, p["fc2_latent"], quantized=fc2_q)
        shared = self._mlp(
            shared_in,
            p["shared_up"],
            p["shared_down"],
            tp_reduce,
            x_q=shared_q,
            plan_down=p.get("plan_shared_down"),
        )
        return (routed, shared) if split_output else routed + shared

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

    def _norm_reads_q(
        self,
        streams: torch.Tensor,
        pending: tuple[Any, torch.Tensor, torch.Tensor] | None,
        reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        read_streams: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        plans: tuple[Any, ...] = (None, None),
        keep: bool = True,
    ) -> tuple[torch.Tensor | None, list[torch.Tensor], list[Any]]:
        """Apply the pending stream write and return ``(streams, bf16_outs, quant_outs)``."""
        if (
            not self.batch_invariant
            and streams.is_cuda
            and read_streams == self._read_streams
            and supports_wide_residual_reads(streams, pending, reads)
        ):
            rows = streams.shape[0]
            active: list[Any] = [
                (p if (p is not None and p.wants(rows)) else None) for p in plans[: len(reads)]
            ]
            kinds = tuple(p.kind if p is not None else None for p in active)
            if len(reads) == 2 and kinds in (("nvfp4", "fp8"), ("fp8", "nvfp4")):
                swap = kinds == ("fp8", "nvfp4")
                r_order = (reads[1], reads[0]) if swap else (reads[0], reads[1])
                nvfp4_p, fp8_p = (active[1], active[0]) if swap else (active[0], active[1])
                out_streams, (y_nvfp4, y_fp8), q_nvfp4, q_fp8 = wide_residual_reads_nvfp4_fp8(
                    streams,
                    pending,
                    r_order,
                    self.eps,
                    nvfp4_p.scale,
                    fp8_p.scale,
                    keep=keep,
                )
                if swap:
                    return out_streams, [y_fp8, y_nvfp4], [q_fp8, q_nvfp4]
                return out_streams, [y_nvfp4, y_fp8], [q_nvfp4, q_fp8]
            if any(k == "fp8" for k in kinds) and all(k in (None, "fp8") for k in kinds):
                q_scales = tuple(p.scale if p is not None else None for p in active)
                out_streams, outs, q_datas = wide_residual_reads_fp8(
                    streams, pending, reads, self.eps, q_scales, keep=keep
                )
                return out_streams, outs, q_datas
            if any(k == "nvfp4" for k in kinds) and all(k in (None, "nvfp4") for k in kinds):
                q_scales = tuple(p.scale if p is not None else None for p in active)
                out_streams, outs, q_datas, q_sfs = wide_residual_reads_nvfp4(
                    streams, pending, reads, self.eps, q_scales, keep=keep
                )
                qs = [(qd, qs) if qd is not None else None for qd, qs in zip(q_datas, q_sfs)]
                return out_streams, outs, qs
            out_streams, outs = wide_residual_reads(streams, pending, reads, self.eps, keep=keep)
            return out_streams, outs, [None] * len(outs)
        if pending is not None:
            update, write, retain = pending
            if isinstance(update, (tuple, list)):
                update = update[0] + update[1]
            streams = torch.addcmul(
                streams * retain[:, None], update.float()[:, None], write[:, None]
            )
        outs = [read_streams(streams, factors, weight) for factors, weight in reads]
        return (streams if keep else None), outs, [None] * len(outs)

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
        if isinstance(views["experts_up"], torch.Tensor):
            # A prefill step can route many more expert rows than a decode graph. The bound keeps
            # the activation temporaries of such a step to _ACT_ROWS rows, with a bitwise equal
            # result. The SM90 quantized experts bound theirs in grouped_chunked_experts.
            views["expert_op"] = (
                partial(grouped_experts, mm_fn=grouped_mm_sm90, act_rows=_ACT_ROWS)
                if self.batch_invariant
                else partial(grouped_experts, act_rows=_ACT_ROWS)
            )
        elif self.batch_invariant:
            views["expert_op"] = partial(views["expert_op"], batch_invariant=True)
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
            bcg = core._bcg_state
            assert bcg is not None, "Breakable CUDA graph forward requires _prepare_bcg_step."
            return _PreparedStep(
                metadata,
                bcg.step,
                bcg.plan,
                bcg.gdp_step,
                core._read_streams,
                core.tp_reduce,
                core.attn_dp and any(metadata.all_rank_num_tokens),
                core._dp_sizes(metadata.all_rank_num_tokens, rows) if core.attn_dp else None,
            )
        step = attention_step_args(metadata, n_rows=rows, decode=self.decode) if rows else None
        plan = (
            (
                core.index.decode_plan(metadata, rows)
                if self.decode
                else core.index.prefill_plan(metadata, rows)
            )
            if rows and core.index is not None and core.has_local_attention
            else None
        )
        read_streams, tp_reduce = core._read_streams, core.tp_reduce
        if (
            step is not None
            and core.nvfp4_kv
            and step["predicted_tokens_per_seq"] > 1
            and core.batch_invariant
        ):
            # Match ordinary decode rounding before verified candidates enter FP4 KV in BI mode.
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
            (
                prepare_gdp_step(metadata, rows, batch_invariant=True)
                if core.batch_invariant
                else prepare_gdp_step(metadata, rows)
            )
            if rows and core.has_gdp
            else None,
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
                nn.functional.embedding(embedding_ids(input_ids), core.w["embed"])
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
        if in_bcg:
            assert not lora_params, "BreakableCUDAGraph does not support LoRA adapters."
        n_rows = streams.shape[0]
        step, plan = prepared.step, prepared.plan
        read_streams, tp_reduce = prepared.read_streams, prepared.tp_reduce

        # Resolve step-level side-stream MoE overlap mode once before the layer loop.
        dep_ovl = False
        dep_ovl_nccl = False
        tp_ovl = False
        bcg_ovl = False
        bcg_dep_lam = False
        bcg_rag_sizes: list[int] | None = None
        sizes = prepared.dp_sizes
        rag_sizes: list[int] | None = None
        if not in_bcg and core._moe_stream is not None and n_rows > 0:
            if core.attn_dp:
                if core._dep_lam is not None and sizes is None and core._dep_lam.fits_rows(n_rows):
                    dep_ovl = True
                elif md.all_rank_num_tokens is not None and all(
                    n > 0 for n in md.all_rank_num_tokens
                ):
                    dep_ovl_nccl = True
                    cand = sizes if sizes is not None else [n_rows] * core.dp_size
                    if core._dep_lam_rag is not None and core._dep_lam_rag.fits_sizes(cand):
                        rag_sizes = cand
            else:
                tp_ovl = True
        elif in_bcg and core._moe_stream is not None and core.attn_dp and n_rows > 0:
            # Inside BreakableCUDAGraph all DP ranks pad to identical bucket n_rows, so fork
            # moe_stream after each eager mixer break to overlap MoE with o_proj/gdp_out + MLP.
            bcg_ovl = True
            if core._dep_lam is not None and core._dep_lam.fits_rows(n_rows):
                bcg_dep_lam = True
            else:
                cand = [n_rows] * core.dp_size
                if core._dep_lam_rag is not None and core._dep_lam_rag.fits_sizes(cand):
                    bcg_rag_sizes = cand

        main_stream = (
            torch.cuda.current_stream(streams.device)
            if (dep_ovl or dep_ovl_nccl or tp_ovl or bcg_ovl)
            else None
        )
        moe_stream = core._moe_stream
        fork_evs = core._fork_evs
        join_evs = core._join_evs
        ar1_evs = core._ar1_evs
        ar2_evs = core._ar2_evs
        id_reduce = core._identity_reduce
        pending = None

        for p in core._layers:
            i = p["layer_idx"]
            kind = p["kind"]
            if kind in (_GDP, _MLP):
                streams, (x,), (x_q,) = core._norm_reads_q(
                    streams,
                    pending,
                    ((p["res_read"], p["norm_in"]),),
                    read_streams,
                    plans=(p.get("plan_x"),),
                )
                if kind == _GDP:
                    if in_bcg:
                        proj = core.mm(x, p["gdp_in"], quantized=x_q)
                        g_buf = proj.new_empty((n_rows, core.gdp_v))
                        core._bcg_gdp_break(i, proj, g_buf)
                        u = tp_reduce(core.mm(g_buf, p["gdp_out"]))
                    else:
                        u = tp_reduce(
                            core.mm(
                                core._gdp_mixer(p, x, md, i, prepared.gdp_step, x_q=x_q),
                                p["gdp_out"],
                            )
                        )
                else:
                    u = core._mlp(
                        x,
                        p["up"],
                        p["down"],
                        tp_reduce,
                        i,
                        lora_params,
                        x_q=x_q,
                        plan_down=p.get("plan_down"),
                    )
                pending = (u, p["res_write"], p["res_retain"])
            else:
                # The router reads the block input before the mixer writes.
                streams, (routed_in, x), (routed_q, x_q) = core._norm_reads_q(
                    streams,
                    pending,
                    ((p["shortcut_read"], p["shortcut_norm"]), (p["mix_read"], p["norm_in"])),
                    read_streams,
                    plans=(p.get("plan_routed"), p.get("plan_x")),
                )
                if dep_ovl or dep_ovl_nccl:
                    fork_evs[i].record(main_stream)
                    moe_stream.wait_event(fork_evs[i])
                    try:
                        core._record_quant_stream(routed_in, routed_q, moe_stream)
                        with torch.cuda.stream(moe_stream):
                            if dep_ovl:
                                routed = core._moe_routed_dep_lamport(p, routed_in, routed_q)
                            else:
                                routed = core._moe_routed_dep_nccl(
                                    p, routed_in, sizes, rag_sizes, routed_q
                                )
                            routed.record_stream(main_stream)
                            join_evs[i].record(moe_stream)
                        if kind == _ATTN_MOE:
                            u = core.attention(
                                core._kv_layer[i],
                                p,
                                x,
                                step,
                                md,
                                tp_reduce,
                                plan,
                                i,
                                lora_params,
                                x_q=x_q,
                            )
                        else:
                            u = tp_reduce(
                                core.mm(
                                    core._gdp_mixer(p, x, md, i, prepared.gdp_step, x_q=x_q),
                                    p["gdp_out"],
                                )
                            )
                        streams, (shared_in,), (shared_q,) = core._norm_reads_q(
                            streams,
                            (u, p["mix_write"], p["mix_retain"]),
                            ((p["moe_read"], p["pre_moe_norm"]),),
                            read_streams,
                            plans=(p.get("plan_shared"),),
                        )
                        shared = core._mlp(
                            shared_in,
                            p["shared_up"],
                            p["shared_down"],
                            tp_reduce,
                            x_q=shared_q,
                            plan_down=p.get("plan_shared_down"),
                        )
                    except BaseException:
                        main_stream.wait_stream(moe_stream)
                        raise
                    main_stream.wait_event(join_evs[i])
                    pending = ((routed, shared), p["moe_write"], p["moe_retain"])
                elif tp_ovl:
                    fork_evs[i].record(main_stream)
                    moe_stream.wait_event(fork_evs[i])
                    try:
                        core._record_quant_stream(routed_in, routed_q, moe_stream)
                        with torch.cuda.stream(moe_stream):
                            mixed = core._moe_routed_tp_local(p, routed_in, routed_q)
                        if kind == _ATTN_MOE:
                            u = core.attention(
                                core._kv_layer[i],
                                p,
                                x,
                                step,
                                md,
                                tp_reduce,
                                plan,
                                i,
                                lora_params,
                                x_q=x_q,
                            )
                        else:
                            u = tp_reduce(
                                core.mm(
                                    core._gdp_mixer(p, x, md, i, prepared.gdp_step, x_q=x_q),
                                    p["gdp_out"],
                                )
                            )
                        ar1_evs[i].record(main_stream)
                        moe_stream.wait_event(ar1_evs[i])
                        with torch.cuda.stream(moe_stream):
                            mixed = tp_reduce(mixed)
                            ar2_evs[i].record(moe_stream)
                            fc2_in, fc2_q = core._norm_rounded_q(
                                mixed, p["fc2_norm"], p.get("plan_fc2")
                            )
                            routed = core.mm(fc2_in, p["fc2_latent"], quantized=fc2_q)
                            routed.record_stream(main_stream)
                            join_evs[i].record(moe_stream)
                        streams, (shared_in,), (shared_q,) = core._norm_reads_q(
                            streams,
                            (u, p["mix_write"], p["mix_retain"]),
                            ((p["moe_read"], p["pre_moe_norm"]),),
                            read_streams,
                            plans=(p.get("plan_shared"),),
                        )
                        shared_raw = core._mlp(
                            shared_in,
                            p["shared_up"],
                            p["shared_down"],
                            id_reduce,
                            x_q=shared_q,
                            plan_down=p.get("plan_shared_down"),
                        )
                        main_stream.wait_event(ar2_evs[i])
                        shared = tp_reduce(shared_raw)
                    except BaseException:
                        main_stream.wait_stream(moe_stream)
                        raise
                    main_stream.wait_event(join_evs[i])
                    pending = ((routed, shared), p["moe_write"], p["moe_retain"])
                elif bcg_ovl:
                    if kind == _ATTN_MOE:
                        qkv = core.mm(x, p["qkv"], quantized=x_q)
                        iq_ik = (
                            core.mm(x, p["idx"], quantized=x_q) if core.index is not None else qkv
                        )
                        a_buf = qkv.new_empty((n_rows, core.heads_q * core.head_dim))
                        core._bcg_attn_break(i, qkv, iq_ik, a_buf)
                    else:
                        proj = core.mm(x, p["gdp_in"], quantized=x_q)
                        g_buf = proj.new_empty((n_rows, core.gdp_v))
                        core._bcg_gdp_break(i, proj, g_buf)
                    fork_evs[i].record(main_stream)
                    moe_stream.wait_event(fork_evs[i])
                    try:
                        core._record_quant_stream(routed_in, routed_q, moe_stream)
                        with torch.cuda.stream(moe_stream):
                            if bcg_dep_lam:
                                routed = core._moe_routed_dep_lamport(p, routed_in, routed_q)
                            else:
                                routed = core._moe_routed_dep_nccl(
                                    p, routed_in, None, bcg_rag_sizes, routed_q
                                )
                            routed.record_stream(main_stream)
                            join_evs[i].record(moe_stream)
                        u = (
                            tp_reduce(core.mm(a_buf, p["o"]))
                            if kind == _ATTN_MOE
                            else tp_reduce(core.mm(g_buf, p["gdp_out"]))
                        )
                        streams, (shared_in,), (shared_q,) = core._norm_reads_q(
                            streams,
                            (u, p["mix_write"], p["mix_retain"]),
                            ((p["moe_read"], p["pre_moe_norm"]),),
                            read_streams,
                            plans=(p.get("plan_shared"),),
                        )
                        shared = core._mlp(
                            shared_in,
                            p["shared_up"],
                            p["shared_down"],
                            tp_reduce,
                            x_q=shared_q,
                            plan_down=p.get("plan_shared_down"),
                        )
                    except BaseException:
                        main_stream.wait_stream(moe_stream)
                        raise
                    main_stream.wait_event(join_evs[i])
                    pending = ((routed, shared), p["moe_write"], p["moe_retain"])
                else:
                    if kind == _ATTN_MOE:
                        if in_bcg:
                            qkv = core.mm(x, p["qkv"], quantized=x_q)
                            iq_ik = (
                                core.mm(x, p["idx"], quantized=x_q)
                                if core.index is not None
                                else qkv
                            )
                            a_buf = qkv.new_empty((n_rows, core.heads_q * core.head_dim))
                            core._bcg_attn_break(i, qkv, iq_ik, a_buf)
                            u = tp_reduce(core.mm(a_buf, p["o"]))
                        else:
                            u = core.attention(
                                core._kv_layer[i],
                                p,
                                x,
                                step,
                                md,
                                tp_reduce,
                                plan,
                                i,
                                lora_params,
                                x_q=x_q,
                            )
                    else:
                        if in_bcg:
                            proj = core.mm(x, p["gdp_in"], quantized=x_q)
                            g_buf = proj.new_empty((n_rows, core.gdp_v))
                            core._bcg_gdp_break(i, proj, g_buf)
                            u = tp_reduce(core.mm(g_buf, p["gdp_out"]))
                        else:
                            u = tp_reduce(
                                core.mm(
                                    core._gdp_mixer(p, x, md, i, prepared.gdp_step, x_q=x_q),
                                    p["gdp_out"],
                                )
                            )
                    streams, (shared_in,), (shared_q,) = core._norm_reads_q(
                        streams,
                        (u, p["mix_write"], p["mix_retain"]),
                        ((p["moe_read"], p["pre_moe_norm"]),),
                        read_streams,
                        plans=(p.get("plan_shared"),),
                    )
                    u = core.moe(
                        p,
                        routed_in,
                        shared_in,
                        sizes,
                        tp_reduce,
                        routed_q=routed_q,
                        shared_q=shared_q,
                        split_output=True,
                    )
                    pending = (u, p["moe_write"], p["moe_retain"])

        if not core.is_last_pp:
            if pending is not None:
                update, write, retain = pending
                if isinstance(update, (tuple, list)):
                    update_f32 = (update[0] + update[1]).float()
                else:
                    update_f32 = update.float()
                streams = torch.addcmul(
                    streams * retain[:, None], update_f32[:, None], write[:, None]
                )
            pp_send_tensors([streams.contiguous()])
            return streams[:, 0].to(core.dtype)

        _, (out,), _ = core._norm_reads_q(
            streams,
            pending,
            ((core._readout, core.w["final_norm"]),),
            read_streams,
            keep=False,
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


class DepShardedLmHead(nn.Module):
    """Vocab-sharded FP8 LM head across attention-DP ranks via Lamport or NCCL/helix exchange."""

    dep_sharded = True
    tp_mode = None
    gather_output = False
    padding_size = 0

    def __init__(
        self,
        head: nn.Module,
        dp_size: int,
        tp_group: list[int],
        process_group: Any,
        vocab_size: int,
        mapping: Any = None,
        hidden_size: int = 0,
        max_rows: int = _DEP_LMHEAD_MAX_ROWS,
    ) -> None:
        super().__init__()
        self._head = head
        self._dp = dp_size
        self._tp_group = tp_group
        self._pg = process_group
        self._vocab = vocab_size
        self._shard = vocab_size // dp_size
        self._mapping = mapping
        self._hidden = hidden_size
        self._max_rows = max(1, min(_DEP_LMHEAD_MAX_ROWS, int(max_rows)))
        self._lam: Any = None
        self._lam_inited = False
        self.out_features = vocab_size
        self.num_embeddings = vocab_size
        self.vocab_size_padded = vocab_size

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._head, name)

    @property
    def weight(self) -> Any:
        return self._head.weight

    @property
    def input_scale(self) -> Any:
        return self._head.input_scale

    @property
    def weight_scale(self) -> Any:
        return self._head.weight_scale

    @property
    def inv_input_scale(self) -> Any:
        return self._head.inv_input_scale

    @property
    def kv_scales(self) -> Any:
        return self._head.kv_scales

    @property
    def inv_kv_scales(self) -> Any:
        return self._head.inv_kv_scales

    @property
    def quant_config(self) -> Any:
        return self._head.quant_config

    @property
    def dtype(self) -> Any:
        return self._head.dtype

    def init_lamport(
        self,
        device: torch.device,
        hidden: int | None = None,
        *,
        max_rows: int | None = None,
    ) -> None:
        """Initialize the DEP LMHead Lamport ring eagerly before CUDA graph capture."""
        if (
            self._lam_inited
            or self._mapping is None
            or device.type != "cuda"
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        dim = hidden or self._hidden or int(self._head.weight.shape[1])
        if dim <= 0:
            return
        self._lam_inited = True
        rows = self._max_rows if max_rows is None else max(1, min(self._max_rows, int(max_rows)))
        out_dt = self._head.dtype or torch.bfloat16
        elem_b = 4 if out_dt == torch.float32 else 2
        self._lam = build_dep_lmhead_lamport(
            self._mapping,
            dim,
            self._shard,
            elem_b,
            max_rows=rows,
            device=device,
        )

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        m = x.shape[0]
        if torch.cuda.is_current_stream_capturing():
            max_m = m
        elif self._mapping is not None:
            # Exchange row count on CPU (MPI) so eager/mixed steps avoid a GPU stream sync.
            max_m = max(Distributed.get(self._mapping).tp_allgather(m))
        else:
            counts = allgather(
                torch.tensor([m], dtype=torch.int32, device=x.device),
                None,
                self._tp_group,
                self._pg,
            )
            max_m = int(counts.max().item())
        if max_m == 0:
            return x.new_empty((0, self._vocab))
        x_in = x.contiguous()
        if m < max_m:
            pad = x_in.new_zeros((max_m - m, x_in.shape[1]))
            x_in = torch.cat([x_in, pad], dim=0)
        if not self._lam_inited:
            self.init_lamport(x_in.device, hidden=x_in.shape[1])
        out_dt = self._head.dtype or x_in.dtype
        if (
            self._lam is not None
            and x_in.dtype == torch.bfloat16
            and self._head.weight.dtype == torch.float8_e4m3fn
            and self._head.input_scale is not None
            and self._head.weight_scale is not None
            and self._lam.fits_rows(max_m, 4 if out_dt == torch.float32 else 2)
        ):
            x_all_fp8 = dep_lmhead_allgather_fp8(x_in, self._head.input_scale, self._lam)
            shard_out = fp8_preq_projection(
                x_all_fp8,
                self._head.weight,
                self._head.input_scale,
                self._head.weight_scale,
                out_dtype=out_dt,
            )
            out = dep_lmhead_alltoall_transpose(shard_out, self._lam)
            return out if m == max_m else out[:m]
        x_all = allgather(x_in, None, self._tp_group, self._pg)
        shard_out = self._head(x_all)
        chunks = [c.contiguous() for c in shard_out.view(self._dp, max_m, self._shard).unbind(0)]
        gathered = alltoall_helix(chunks, self._tp_group)[0]
        out = gathered.permute(1, 0, 2).reshape(max_m, self._vocab)
        return out if m == max_m else out[:m]


class DepDraftHead:
    """Zero-A2A local-shard greedy head for DEP vocab-sharded FP8 LMHead inside CUDA graphs."""

    def __init__(self, lm_head: DepShardedLmHead) -> None:
        self._lm_head = lm_head
        self._group_greedy_allowed = False

    def set_group_greedy_allowed(self, allowed: bool) -> None:
        """Gate draft-head execution on the cross-DP-rank synchronized greedy decision."""
        self._group_greedy_allowed = allowed

    def supports(self, rows: int) -> bool:
        lam = self._lm_head._lam
        if (
            lam is None
            or not self._group_greedy_allowed
            or not torch.cuda.is_current_stream_capturing()
        ):
            return False
        head = self._lm_head._head
        out_dt = head.dtype or torch.bfloat16
        return (
            head.weight.dtype == torch.float8_e4m3fn
            and head.input_scale is not None
            and head.weight_scale is not None
            and lam.fits_rows(rows, 4 if out_dt == torch.float32 else 2)
        )

    def sample(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        x_in = x.reshape(-1, x.shape[-1]).contiguous()
        lam = self._lm_head._lam
        head = self._lm_head._head
        out_dt = head.dtype or x_in.dtype
        x_all_fp8 = dep_lmhead_allgather_fp8(x_in, head.input_scale, lam)
        shard_out = fp8_preq_projection(
            x_all_fp8,
            head.weight,
            head.input_scale,
            head.weight_scale,
            out_dtype=out_dt,
        )
        return dep_lmhead_argmax_exchange(shard_out, lam, out=out)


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


# The CELLS of the FP8 KV ops certify these page sizes.
_FP8_KV_TOKENS_PER_BLOCK = frozenset({16, 32, 64})


class ShortcutForCausalLM(DecoderModelForCausalLM):
    step_targets = (PrefillTarget, DecodeTarget)
    resets_recurrent_state_in_context = True
    #: The quantized KV page formats this target serves, apart from the NVFP4 pages of the
    #: mixed-precision checkpoint, which the family routing admits. A target that declares FP8
    #: pages binds their kernels on its decoder (`ShortcutDecoder.fp8_kv_ops`).
    kv_cache_quant_algos: ClassVar[frozenset[QuantAlgo]] = frozenset()

    @classmethod
    def cache_format_refusal(
        cls,
        kv_quant: QuantAlgo | None,
        cache: Any,
        *,
        mapping: Any,
        spec: Any,
        deterministic: bool,
    ) -> str | None:
        """Return why this target cannot serve the KV cache format, or None when it can.

        Routing calls this before any weight loads, after the family checks, on the text
        class of the routed target. A target that declares FP8 pages can refuse the
        deployments that its accuracy evidence does not cover, by layout (`mapping`), by
        speculative decoding (`spec`) or under FORCE_DETERMINISTIC=1 (`deterministic`).

        Args:
            kv_quant: The KV algorithm the engine runs (`engine_kv_cache_quant_algo`); None
                for a BF16 KV cache.
            cache: The `kv_cache_config` of the deployment.
            mapping: The `Mapping` of the deployment.
            spec: The speculative-decoding config of the deployment, or None.
            deterministic: Whether FORCE_DETERMINISTIC=1 requires batch-invariant kernels.
        """
        if kv_quant != QuantAlgo.FP8:
            return None
        if QuantAlgo.FP8 not in cls.kv_cache_quant_algos:
            return (
                "Quantized KV with FP8 pages requires a target that declares them; "
                f"{cls.__name__} does not."
            )
        decoder = getattr(cls, "decoder_cls", None)
        if decoder is not None and decoder.fp8_kv_ops is None:
            return (
                f"Quantized KV with FP8 pages requires FP8 kernels; {decoder.__name__} binds none."
            )
        if cache.tokens_per_block not in _FP8_KV_TOKENS_PER_BLOCK:
            return (
                "Quantized KV with FP8 pages requires kv_cache_config.tokens_per_block of "
                f"16, 32 or 64, not {cache.tokens_per_block}."
            )
        return None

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
        sm100_103 = not isinstance(self, ShortcutSm90ForCausalLM) and archs.is_sm100_or_sm103()
        if (
            sm100_103
            and getattr(self.model, "is_last_pp", False)
            and self.lm_head is not None
            and getattr(self.lm_head, "weight", None) is not None
            and getattr(self.model, "attn_dp", False)
            and not getattr(self.model, "batch_invariant", False)
            and getattr(self.model, "dp_size", 1) > 1
            and cfg.vocab_size % self.model.dp_size == 0
            and self.lm_head.weight.dtype == torch.float8_e4m3fn
        ):
            from tensorrt_llm._torch.modules.linear import TensorParallelMode
            from tensorrt_llm.mapping import Mapping

            m = model_config.mapping
            head_mapping = Mapping(
                world_size=m.world_size,
                rank=m.rank,
                gpus_per_node=m.gpus_per_node,
                tp_size=m.tp_size,
                enable_attention_dp=False,
            )
            lm_head_cls = type(self.lm_head)
            sharded = lm_head_cls(
                cfg.vocab_size,
                cfg.hidden_size,
                dtype=cfg.torch_dtype,
                mapping=head_mapping,
                tensor_parallel_mode=TensorParallelMode.COLUMN,
                gather_output=False,
                reduce_output=False,
                quant_config=self._resolve_lm_head_quant_config(model_config),
                output_dtype=model_config.lm_head_output_dtype,
            )
            self.lm_head = DepShardedLmHead(
                sharded,
                self.model.dp_size,
                self.model.tp_group,
                self.model.process_group,
                cfg.vocab_size,
                mapping=self.model._mapping,
                hidden_size=cfg.hidden_size,
                max_rows=self.model._dep_lamport_row_cap(None) or _DEP_LMHEAD_MAX_ROWS,
            )
            self.model._on_bind_cache_layout = self.lm_head.init_lamport
            logger.info(
                f"Nemotron Shortcut DEP{self.model.dp_size} vocab-sharded FP8 LMHead active "
                f"(shard={cfg.vocab_size // self.model.dp_size})"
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
        self._dep_draft_head: DepDraftHead | None = None
        # Opt into upstream one-engine speculative fast paths (fused_strict_accept, zero-copy
        # accepted_tokens.flatten(), and step-0 epilogue) unless deterministic mode is requested.
        self.spec_decode_fast_paths = not self.model.batch_invariant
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
                spec_decode_fast_paths=self.spec_decode_fast_paths,
            )
            # DraftLayer has no GDP layers, so overlap target state promotion beside drafting.
            if (
                torch.cuda.is_available()
                and getattr(self.spec_worker, "is_mtp_eagle", False)
                and not getattr(self.spec_worker, "_uses_external_shared_target_kv", True)
                and getattr(self.spec_worker, "_promotion_stream", None) is None
                and not self.model.batch_invariant
            ):
                self.spec_worker._promotion_stream = torch.cuda.Stream()
                self.spec_worker._promotion_done = torch.cuda.Event()
            # Install DepDraftHead only for fused advanced sampling. Non-fused modes keep local
            # sampling intact and fall back to eager if DP ranks mix greedy and sampled batches.
            spec_adv_mode = getattr(spec, "advanced_sampling_mode", None)
            use_fused_advanced_sampling = spec_adv_mode is None or bool(
                getattr(spec_adv_mode, "is_fused", False)
            )
            if (
                isinstance(self.lm_head, DepShardedLmHead)
                and hasattr(self.spec_worker, "draft_head")
                and bool(getattr(model_config, "use_cuda_graph", False))
                and use_fused_advanced_sampling
            ):
                self._dep_draft_head = DepDraftHead(self.lm_head)
                self.spec_worker.draft_head = self._dep_draft_head
                worker = self.spec_worker
                orig_sample = worker._sample_tokens_for_batch
                worker._dep_precomputed_tokens = None

                def _shortcut_sample_tokens_for_batch(
                    logits: torch.Tensor,
                    spec_metadata: Any,
                    num_contexts: int,
                    batch_size: int,
                ) -> torch.Tensor:
                    pre = worker._dep_precomputed_tokens
                    if pre is not None:
                        worker._dep_precomputed_tokens = None
                        return pre
                    return orig_sample(logits, spec_metadata, num_contexts, batch_size)

                worker._sample_tokens_for_batch = _shortcut_sample_tokens_for_batch

    @property
    def samples_from_vocab_shards(self) -> bool:
        """Return False: DepDraftHead handles greedy argmax only, not sharded temperature sampling."""
        return False

    @property
    def samples_greedy_from_vocab_shards(self) -> bool:
        """Enable cross-DP-rank greedy flag sync without capturing temperature-only graphs."""
        return getattr(self, "_dep_draft_head", None) is not None

    @property
    def requires_adp_capture_key_agreement(self) -> bool:
        """Require cross-DP-rank CUDA graph capture-key agreement for the sharded LM head."""
        return isinstance(getattr(self, "lm_head", None), DepShardedLmHead)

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
            gdp_step=(
                (
                    prepare_gdp_step(md, live, batch_invariant=True)
                    if getattr(core, "batch_invariant", False)
                    else prepare_gdp_step(md, live)
                )
                if core.has_gdp
                else None
            ),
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
                gather_hidden = hidden[spec_metadata.gather_ids]
                # Require explicit cross-DP-rank greedy agreement so idle dummy-padded ranks
                # never replay DepDraftHead against peer DepShardedLmHead graphs.
                group_greedy = getattr(spec_metadata, "group_all_greedy_sample", None)
                group_greedy_ok = (
                    bool(getattr(spec_metadata, "is_all_greedy_sample", False))
                    and group_greedy is True
                )
                dep_draft_head = getattr(self, "_dep_draft_head", None)
                if dep_draft_head is not None:
                    # Without rejection sampling, draft steps take greedy argmax on both greedy
                    # and advanced graphs; keep draft collectives enabled whenever the group ran
                    # the synchronized sampling vote.
                    draft_allowed = group_greedy_ok or (
                        group_greedy is not None
                        and not bool(getattr(spec_metadata, "use_rejection_sampling", False))
                    )
                    dep_draft_head.set_group_greedy_allowed(draft_allowed)
                logprob_state = getattr(spec_metadata, "_logprob_state", None)
                wants_logprobs = bool(
                    isinstance(logprob_state, (tuple, list))
                    and len(logprob_state) > 1
                    and logprob_state[1]
                )
                # Ignore runner.py's internal return_context_logits=True gather marker on
                # decode-only group-greedy steps; real score requests disable group_greedy_ok
                # or set return_generation_logits / logprob_state.
                use_dep_verify_argmax = (
                    dep_draft_head is not None
                    and group_greedy_ok
                    and attn_metadata.num_contexts == 0
                    and not wants_logprobs
                    and not getattr(spec_metadata, "return_generation_logits", False)
                    and not getattr(spec_metadata, "enable_penalty", False)
                    and getattr(spec_metadata, "watermark_ready", False) is not True
                    and getattr(spec_metadata, "runtime_draft_len", 0) > 0
                    and self.spec_worker.guided_decoder is None
                    and self.spec_worker._verifies_target_by_argmax()
                    and dep_draft_head.supports(gather_hidden.shape[0])
                )
                if use_dep_verify_argmax:
                    self.spec_worker._dep_precomputed_tokens = dep_draft_head.sample(gather_hidden)
                    logits = torch.empty((0, 0), dtype=hidden.dtype, device=hidden.device)
                else:
                    logits = self.logits_processor(gather_hidden, self.lm_head, attn_metadata, True)
                try:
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
                    if hasattr(self.spec_worker, "_dep_precomputed_tokens"):
                        self.spec_worker._dep_precomputed_tokens = None
                    if dep_draft_head is not None:
                        dep_draft_head.set_group_greedy_allowed(False)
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
