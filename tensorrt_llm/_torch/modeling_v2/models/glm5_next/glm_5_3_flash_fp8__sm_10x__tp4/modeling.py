# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash block-FP8 on sm_100 / sm_103, tp4: model construction and forward.

The checkpoint is the composite ``Glm5NextForConditionalGeneration`` release, served text
only (``disable_mm_encoder``). The engine builds ``ModelingV2Glm53FlashFp8Sm10xTp4``, a
``DecoderModelForCausalLM`` shell around ``Glm53FlashFp8Sm10xTp4Core``; one-model MTP
drafts with the checkpoint's MTP layer through the engine's speculative worker.

Each step runs one of two targets:

- ``PrefillTarget`` for steps with context rows, sequence parallel: rank ``r`` owns rows
  ``[r * n, (r + 1) * n)`` of the packed step (``n = ceil(T / 4)``) and keeps the mHC
  streams of those rows only, so every boundary (post-mapping, pre-mapping, RMSNorm) runs
  over a quarter of the rows. Each sublayer is all-gather, the sublayer over all rows,
  reduce-scatter: the same bytes as the all-reduce it replaces. KDA, the MoE and the dense
  MLPs produce head- or intermediate-split partials as under TP. The MLA layers attend
  their context rows sequence parallel (all 64 heads, the owned rows only, zero for the
  others, so the reduce-scatter leaves each owned row's full value). Mixed steps use head
  parallelism for generation rows except in short rejection-sampling prefill graphs, where
  those rows join the sequence-parallel context rows.
- ``DecodeTarget`` for generation-only steps (the steps CUDA graphs capture): the decoder
  over every row under TP, with the TP all-reduce of a step of up to 128 rows fused into the
  mHC boundary after each sublayer.

Every layer's computation is this target's: ``layers/`` holds the KDA, sparse MLA, FFN and
mHC layers on catalog and target operations, ``weights.py`` reads the checkpoint, and
``schedule.py`` derives the step's row schedules from the engine's prepared metadata.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Mapping, Optional, Union

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._ipc_utils import can_access_peer
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.attention.backends.sparse.glm_kpool.metadata import Glm5NextMamba2Metadata
from tensorrt_llm._torch.distributed.ops import get_allreduce_workspace
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._router_index import (
    disable_v2_by_default,
    step_contract_enabled,
)
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import allreduce, allreduce_group_args
from tensorrt_llm._torch.modeling_v2.catalog.graph.eager_on_graph import eager_on_graph
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.modules.logits_cast import widen_logits_to_fp32
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.speculative import get_spec_worker, should_use_separate_draft_kv_cache
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy
from tensorrt_llm.inputs.multimodal_data import has_multimodal_input
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping as ParallelMapping

from ..routing import fp8_model_refused
from . import weights as _weights
from .dims import Dims
from .layers.ffn import DenseMlp, MoeLayer
from .layers.kda import KdaGraphState, KdaLayer, KdaLayerCaches, KdaMixedStep
from .layers.mhc import Mhc
from .layers.mla import MlaLayer, SparseAttentionScratch
from .layers.streams import AuxStream
from .ops.comm.mhc_ar_boundary import WORLD as _FUSED_BOUNDARY_WORLD
from .ops.comm.mhc_ar_boundary import max_rows as _fused_boundary_rows
from .ops.comm.mhc_ar_boundary import mhc_ar_boundary
from .ops.comm.sp_collectives import WORLD as _SP_WORLD
from .ops.comm.sp_collectives import (
    SpWorkspace,
    sp_allgather,
    sp_combine_reducescatter,
    sp_gather_ffn_inputs,
    sp_reducescatter,
    sp_vocab_allgather,
)
from .ops.gemm.dsv3_router_gemm import dsv3_router_gemm
from .ops.gemm.fp8_head_gemm import MAX_ROWS as _FP8_HEAD_MAX_ROWS
from .ops.gemm.fp8_head_gemm import fp8_head_gemm
from .ops.gemm.low_m_bf16_gemm import low_m_bf16_gemm
from .ops.moe.decode_moe_engine import new_workspace as new_decode_moe_engine_workspace
from .ops.moe.prefill_moe import PrefillMoeWorkspace
from .ops.quantization.fp8_head import empty_head_copy, quantize_head_into
from .ops.quantization.fp8_quantize_1x128 import fp8_quantize_1x128
from .ops.spec.window_embedding import window_embedding
from .refit import WeightRefit
from .schedule import DENSE_MLP, LINEAR_ATTENTION, MixedRows, StepSchedule
from .spec_worker import GENERATION_GRAPHS_KEY, PassGraphs, build_spec_worker

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.guided_decoder import CapturableGuidedDecoder
    from tensorrt_llm._torch.speculative.interface import SpecMetadata

#: The TP all-reduce of more rows than this runs on NCCL; fewer on the one-shot kernel,
#: whose workspace the fused boundary shares.
_ONESHOT_MAX_ROWS = 512
#: ``TRTLLM_GLM53_FUSED_BOUNDARY=0`` keeps every decode step on the separate all-reduce and
#: ``Mhc.fused_hc``.
_FUSED_BOUNDARY_ENV = "TRTLLM_GLM53_FUSED_BOUNDARY"
_AR_NONE = int(AllReduceFusionOp.NONE)

#: The prepared hybrid-cache metadata fields the KDA layers read (``StepSchedule.build`` reads
#: the GLM ones).
_HYBRID_FIELDS = (
    "state_indices",
    "generation_state_indices",
    "has_initial_states",
    "query_start_loc",
    "query_start_loc_long",
    "kda_max_seqlen",
    "kda_seq_order",
    "kda_cu_chunks",
)
#: The KV cache manager members the layers use: the MLA layers' latent and indexer pools and
#: the KDA layers' state.
_CACHE_MANAGER_MEMBERS = (
    "tokens_per_block",
    "get_latent_state_buffer",
    "get_index_state_buffer",
    "mamba_layer_cache",
)
#: A KDA layer cache's fused-verify replay members, read with MTP.
_KDA_REPLAY_FIELDS = (
    "kda_conv_q",
    "kda_conv_k",
    "kda_conv_v",
    "kda_k_cache",
    "kda_g_cache",
    "kda_v_cache",
    "kda_beta_cache",
    "prev_num_accepted_tokens",
    "commit_conv_window",
)


class _Comm:
    """This rank's TP collectives: the all-reduce (one-shot up to ``_ONESHOT_MAX_ROWS`` rows,
    NCCL above), and the all-gather / reduce-scatter of sequence-parallel prefill (peer-store
    kernels on the group's sequence-parallel workspace, NCCL for steps it does not hold)."""

    def __init__(self, mapping: ParallelMapping, max_tokens: int) -> None:
        self.tp_size = mapping.tp_size
        self.tp_rank = mapping.tp_rank
        self.group = list(mapping.tp_group)
        self.process_group = mapping.tp_group_pg.boxed() if mpi_disabled() else None
        self.small = allreduce_group_args(mapping, int(AllReduceStrategy.ONESHOT))
        self.large = allreduce_group_args(mapping, int(AllReduceStrategy.NCCL))
        # The one-shot all-reduce's Lamport workspace, which the fused boundary also rotates.
        self.workspace = get_allreduce_workspace(mapping)
        # The fused boundary stores through the workspace's peer pointers, which are null
        # without peer access (the library all-reduce then falls back to NCCL).
        self.peer_access = can_access_peer(mapping)
        # The prefill all-gather / reduce-scatter's workspace, for steps of up to the engine's
        # token budget; TRTLLM_GLM53_SP_PUSH=0 keeps every one on NCCL.
        self.sp: Optional[SpWorkspace] = None
        if (
            self.tp_size == _SP_WORLD
            and self.peer_access
            and os.environ.get("TRTLLM_GLM53_SP_PUSH", "1") == "1"
        ):
            self.sp = SpWorkspace(mapping, max_tokens)

    def allreduce(self, x: torch.Tensor) -> torch.Tensor:
        args = self.small if x.shape[0] <= _ONESHOT_MAX_ROWS else self.large
        return allreduce(
            x.contiguous(),
            None,
            None,
            None,
            None,
            op=_AR_NONE,
            eps=0.0,
            trigger_completion_at_end=False,
            **args,
        )

    def gather(self, local: torch.Tensor, num_rows: int) -> torch.Tensor:
        """Every rank's rows ``local`` stacked in rank order, cut to ``num_rows``."""
        return sp_allgather(local, num_rows, self.sp, self.group, self.process_group)

    def gather_ffn(
        self,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        logits: Optional[torch.Tensor],
        num_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Every rank's FP8 rows, K-block-major 1 x 128 scales and router logits (or None),
        gathered in rank order and cut to ``num_rows``."""
        return sp_gather_ffn_inputs(
            x_fp8, x_scale, logits, num_rows, self.sp, self.group, self.process_group
        )

    def scatter(self, partial: torch.Tensor, rows: int) -> torch.Tensor:
        """This rank's ``rows`` rows of the sum of every rank's ``partial`` (rows past the
        step's, the padding of the last blocks, sum to zero)."""
        return sp_reducescatter(partial, rows, self.sp, self.group, self.process_group)

    def scatter_combine(
        self,
        y: torch.Tensor,
        dest: torch.Tensor,
        wts: torch.Tensor,
        addend: torch.Tensor,
        rows: int,
    ) -> torch.Tensor:
        """``scatter`` of the MoE combine of every row (``prefill_experts``' outputs and the
        shared expert's ``addend``), the combine computed in the reduce-scatter."""
        return sp_combine_reducescatter(
            y, dest, wts, addend, rows, self.sp, self.group, self.process_group
        )

    def gather_vocab(
        self, local: torch.Tensor, out_dtype: Optional[torch.dtype] = None
    ) -> torch.Tensor:
        """``[rows, vocab / tp]`` shards -> ``[rows, vocab]``, rank-major along the vocabulary, in
        ``out_dtype`` (``local``'s by default; FP32 widens BF16 shards). Peer-store kernels on the
        sequence-parallel workspace where it holds the shards, NCCL otherwise."""
        out_dtype = local.dtype if out_dtype is None else out_dtype
        return sp_vocab_allgather(local, out_dtype, self.sp, self.group, self.process_group)


def _expand_streams(x: torch.Tensor, mult: int) -> torch.Tensor:
    """``[rows, hidden]`` -> ``[rows, mult, hidden]`` exact copies: the streams diverge at the
    first mixer. Contiguous, because post-mapping writes each stream separately."""
    return x.unsqueeze(-2).expand(-1, mult, -1).contiguous()


def _collapse_streams(streams: torch.Tensor, norm_weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The decoder's output: the streams' unweighted mean (GLM-5.3-Flash's stack ends in a plain
    mean, not a learned head), then the final RMSNorm."""
    return flashinfer_rmsnorm(streams.mean(dim=-2), norm_weight, eps)


class _Layer:
    """One decoder layer's parts: the attention (KDA or MLA), the FFN, the two mHC sites and
    the two RMSNorm weights."""

    def __init__(
        self,
        index: int,
        kind: str,
        attention: Union[KdaLayer, MlaLayer],
        mlp: Union[DenseMlp, MoeLayer],
        hc_attn: Mhc,
        hc_ffn: Mhc,
        input_norm: torch.Tensor,
        post_norm: torch.Tensor,
    ) -> None:
        self.index = index
        self.kind = kind
        self.attention = attention
        self.mlp = mlp
        self.hc_attn = hc_attn
        self.hc_ffn = hc_ffn
        self.input_norm = input_norm
        self.post_norm = post_norm

    @property
    def is_kda(self) -> bool:
        return self.kind == LINEAR_ATTENTION


class _Mtp:
    """The MTP layer: front end, sparse MLA, MoE, head norm; plain residuals, no mHC."""

    def __init__(self, w: _weights.MtpLayerWeights, attention: MlaLayer, mlp: MoeLayer) -> None:
        self.w = w
        self.attention = attention
        self.mlp = mlp


# The largest prefill bucket whose sparse MLA runs inside the graph (``MixedRows``), up to the
# engine's 16,384-token prefill buckets; ``MlaLayer.fits_mixed_graph`` also bounds the per-row
# BF16 score buffers. Longer buckets use the split FP8 context scorer between segments.
_MIXED_GRAPH_MAX_ROWS = 16384


class PrefillTarget:
    """Steps with context rows, sequence parallel over the step's rows (see the module
    docstring)."""

    def __init__(self, core: "Glm53FlashFp8Sm10xTp4Core") -> None:
        self.core = core
        self.comm = core.comm
        self.moe_workspace = PrefillMoeWorkspace()
        self._mixed: Optional[MixedRows] = None
        self._kda_caches = KdaLayerCaches()
        self._kda_graph: Optional[KdaGraphState] = None

    def _capture_mla(self, step: StepSchedule, physical: int) -> bool:
        if not self.core.use_rejection_sampling or physical > _MIXED_GRAPH_MAX_ROWS:
            return False
        rows, remainder = divmod(physical, self.comm.tp_size)
        return remainder == 0 and MlaLayer.fits_mixed_graph(step, rows, self.core.dims.index_kpool)

    def prepare_graph(self, step: StepSchedule, physical: int) -> None:
        """Refresh the KDA layers' device counts and slots and the packed attention layout even when
        the body will replay from a graph."""
        if self.core.use_rejection_sampling:
            if self._kda_graph is None:
                hybrid = step.metadata.mamba_metadata
                self._kda_graph = KdaGraphState(
                    hybrid.state_indices.shape[0], hybrid.state_indices.device
                )
            self._kda_graph.prepare(step)
        if not self._capture_mla(step, physical):
            return
        if self._mixed is None:
            self._mixed = MixedRows(step, _MIXED_GRAPH_MAX_ROWS)
        self._mixed.prepare(step, physical, self.core.dims.index_kpool)

    def forward(
        self, step: StepSchedule, input_ids: torch.Tensor, attn_metadata: AttentionMetadata
    ) -> torch.Tensor:
        core = self.core
        comm = self.comm
        dims = core.dims
        eps = dims.rms_eps
        embeds = torch.nn.functional.embedding(input_ids, core.w.embed)
        num_tokens = embeds.shape[0]
        rows = -(-num_tokens // comm.tp_size)
        first_row = comm.tp_rank * rows
        own = embeds[first_row : first_row + rows]
        if own.shape[0] < rows:
            own = torch.nn.functional.pad(own, (0, 0, 0, rows - own.shape[0]))

        layers = core.layers
        residual = _expand_streams(own, dims.hc_mult)
        post, comb, x = layers[0].hc_attn.pre_mapping(residual)
        x = flashinfer_rmsnorm(x, layers[0].input_norm, eps)
        graph = core._graph_step is not None
        mixed = None
        if graph and self._capture_mla(step, num_tokens):
            assert self._mixed is not None
            mixed = self._mixed.partition(num_tokens, first_row, first_row + rows)
        # A graph bucket's rows past the step's live rows route to no experts.
        live = self._kda_graph.bounds[1:2] if graph and self._kda_graph is not None else None
        for i, layer in enumerate(layers):
            full = comm.gather(x, num_tokens)
            if graph and layer.is_kda and core.use_rejection_sampling:
                attention = layer.attention
                assert isinstance(attention, KdaLayer) and self._kda_graph is not None
                cache = self._kda_caches.get(step.metadata.kv_cache_manager, attention.layer_idx)
                projected = attention.project(full)
                raw = full.new_empty((num_tokens, attention.channels))
                recurrent = full.new_empty((num_tokens, attention.channels))
                attention.graph_prologue(self._kda_graph, cache)
                eager_on_graph(*projected, raw, recurrent, i, inner=self._live_kda)
                attention.graph_epilogue(self._kda_graph, cache, raw, projected.out_gate, recurrent)
                partial = low_m_bf16_gemm(recurrent, attention.w.o_proj)
                del projected, raw, recurrent
            elif mixed is not None:
                assert isinstance(layer.attention, MlaLayer)
                partial = torch.zeros_like(full)
                layer.attention.context_rows(
                    full, step, first_row, first_row + rows, partial, mixed
                )
            elif graph:
                partial = torch.empty_like(full)
                eager_on_graph(full, partial, i, inner=self._live_attention)
            elif layer.is_kda:
                partial = layer.attention.partial(full, step, attn_metadata)
            else:
                partial = self._mla_partial(layer.attention, full, step, rows)
            del full
            residual, post, comb, x = layer.hc_ffn.fused_hc(
                comm.scatter(partial, rows), residual, post, comb, layer.post_norm, eps
            )
            del partial
            mlp_out = self._ffn(layer.mlp, x, num_tokens, first_row, rows, live)
            if i + 1 < len(layers):
                nxt = layers[i + 1]
                residual, post, comb, x = nxt.hc_attn.fused_hc(
                    mlp_out, residual, post, comb, nxt.input_norm, eps
                )
            else:
                residual = layer.hc_ffn.post_mapping(mlp_out, residual, post, comb)
            del mlp_out
        return comm.gather(_collapse_streams(residual, core.w.final_norm, eps), num_tokens)

    def _live_kda(
        self,
        qkv: torch.Tensor,
        beta: torch.Tensor,
        forget: torch.Tensor,
        gate: torch.Tensor,
        raw: torch.Tensor,
        out: torch.Tensor,
        index: int,
    ) -> None:
        """Run the recurrence with real lengths, keeping the projections, the output norm and the
        replay seeding inside the graph. The step's first KDA layer makes the plan the step's layers
        share (``KdaMixedStep``)."""
        step = self.core._graph_step
        assert step is not None
        layer = self.core.layers[index].attention
        assert isinstance(layer, KdaLayer)
        plan = step.kda_mixed
        if plan is None:
            plan = step.kda_mixed = KdaMixedStep(step, layer, beta, self._kda_caches)
        layer.mixed_core(plan, qkv, beta, forget, gate, raw, out)

    def _live_attention(self, full: torch.Tensor, out: torch.Tensor, index: int) -> None:
        """Use only real tokens for KDA, MLA and cache writes, then initialize every graph row."""
        step = self.core._graph_step
        assert step is not None, "prefill attention needs the current batch's schedule"
        n = step.num_ctx_tokens + step.num_generation_tokens
        layer = self.core.layers[index]
        live = full[:n]
        if layer.is_kda:
            value = layer.attention.partial(live, step, step.metadata)
        else:
            rows = -(-n // self.comm.tp_size)
            value = self._mla_partial(layer.attention, live, step, rows)
        out[:n].copy_(value)
        out[n:].zero_()

    def mtp_forward(
        self,
        step: StepSchedule,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        generation_graphs: Optional[PassGraphs] = None,
        pick_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The MTP layer over a step with context rows, sequence parallel like the decoder:
        its row-parallel eh_proj reduce-scatters to the owned rows, the attention and the FFN
        are all-gather, sublayer, reduce-scatter, and the head-normalized output is gathered
        back to every row. With ``generation_graphs`` the generation rows' attention replays
        from those graphs (``generation_partial_from_graph``). With ``pick_rows`` the rows after
        the attention are gathered, those rows picked, and the FFN and the head norm run on them
        under TP, as in a decode step: the output is those rows only."""
        core = self.core
        comm = self.comm
        mtp = core.mtp
        eps = core.dims.rms_eps
        num_tokens = hidden_states.shape[0]
        rows = -(-num_tokens // comm.tp_size)
        own_cols = _mtp_own_columns(core, input_ids, hidden_states)
        residual = comm.scatter(torch.nn.functional.linear(own_cols, mtp.w.eh_proj), rows)
        full = comm.gather(flashinfer_rmsnorm(residual, mtp.w.input_norm, eps), num_tokens)
        partial = self._mla_partial(mtp.attention, full, step, rows, generation_graphs)
        del full
        residual = residual + comm.scatter(partial, rows)
        if pick_rows is not None:
            picked = comm.gather(residual, num_tokens)[pick_rows]
            x = flashinfer_rmsnorm(picked, mtp.w.post_norm, eps)
            picked = picked + comm.allreduce(mtp.mlp.partial(x))
            return flashinfer_rmsnorm(picked, mtp.w.head_norm, eps)
        x = flashinfer_rmsnorm(residual, mtp.w.post_norm, eps)
        residual = residual + self._ffn(mtp.mlp, x, num_tokens, comm.tp_rank * rows, rows)
        return comm.gather(flashinfer_rmsnorm(residual, mtp.w.head_norm, eps), num_tokens)

    def _ffn(
        self,
        mlp: Union[DenseMlp, MoeLayer],
        x: torch.Tensor,
        num_tokens: int,
        first_row: int,
        rows: int,
        live: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """This rank's ``rows`` rows of the FFN output of every row: the reduce-scatter of the
        ranks' intermediate-split partials, from this rank's rows ``x`` (step rows ``first_row``
        on).

        Every FFN GEMM input is the 1 x 128 block-FP8 quantization of the row, a per-row
        function, and so is a MoE row's route: each rank quantizes its own rows and runs the
        router and the top-8 routing on them, and the gather moves FP8 rows, their scales and the
        routes (64 bytes a row) instead of BF16 rows every rank would quantize again, all three
        in one collective that writes the layouts the GEMMs read. Rows at or past the device
        count ``live`` (a graph bucket's padding) route to no experts. The routed MoE's combine
        runs inside the reduce-scatter. Where the MoE reads the router logits instead
        (``MoeLayer.routes_before_gather``), the gather moves those.
        """
        comm = self.comm
        x_fp8, x_scale = fp8_quantize_1x128(x)
        if not isinstance(mlp, MoeLayer):
            x_fp8, x_scale, _ = comm.gather_ffn(x_fp8, x_scale, None, num_tokens)
            return comm.scatter(mlp.partial_from_fp8(x_fp8, x_scale), rows)
        if mlp.routes_before_gather():
            routes = mlp.prefill_routes(x, live, first_row)
            x_fp8, x_scale, routes = comm.gather_ffn(x_fp8, x_scale, routes, num_tokens)
            combine = mlp.prefill_experts_routed(x_fp8, x_scale, routes, self.moe_workspace)
            return comm.scatter_combine(*combine, rows)
        logits = mlp.router_logits(x)
        x_fp8, x_scale, logits = comm.gather_ffn(x_fp8, x_scale, logits, num_tokens)
        return comm.scatter(mlp.prefill_partial(x_fp8, x_scale, logits, self.moe_workspace), rows)

    def _mla_partial(
        self,
        attention: MlaLayer,
        x: torch.Tensor,
        step: StepSchedule,
        rows: int,
        generation_graphs: Optional[PassGraphs] = None,
    ) -> torch.Tensor:
        """This rank's contribution to the MLA output of every row: the full value of its own
        context rows, zero for the other context rows, and the head-shard partial of the
        generation rows (from ``generation_graphs`` when given)."""
        out = x.new_zeros(x.shape)
        num_ctx = step.num_ctx_tokens
        if step.num_contexts:
            lo = min(self.comm.tp_rank * rows, num_ctx)
            hi = min(lo + rows, num_ctx)
            attention.context_rows(x[:num_ctx], step, lo, hi, out)
        if step.num_generations:
            if generation_graphs is None:
                out[num_ctx:] = attention.generation_partial(x[num_ctx:], step)
            else:
                out[num_ctx:] = generation_partial_from_graph(
                    attention, x[num_ctx:], step, generation_graphs
                )
        return out


def generation_partial_from_graph(
    attention: MlaLayer, x: torch.Tensor, step: StepSchedule, graphs: PassGraphs
) -> torch.Tensor:
    """``attention.generation_partial(x, step)`` for the generation rows of a step with
    context rows, from a CUDA graph per request count and window: the rows, their lengths
    and their block tables are copied into buffers the graph reads, and the graph sees them
    as a generation-only step. The first step at a count runs eagerly, then records."""
    num_gens, width = step.num_generations, step.gen_tokens_per_request
    first = step.num_contexts
    lengths = step.kv_lens[first : first + num_gens]
    tables = step.block_tables[first : first + num_gens]
    num_rows, hidden = x.shape
    capacity = graphs.rows * width
    x_in = graphs.buffer("generation_x", (hidden,), x.dtype, x.device, capacity)[:num_rows]
    out = graphs.buffer("generation_out", (hidden,), x.dtype, x.device, capacity)[:num_rows]
    lengths_in = graphs.buffer("generation_lengths", (), lengths.dtype, x.device)[:num_gens]
    tables_in = graphs.buffer("generation_tables", tuple(tables.shape[1:]), tables.dtype, x.device)
    tables_in = tables_in[:num_gens]
    manager = step.metadata.kv_cache_manager
    key = (
        "generation",
        attention.layer_idx,
        num_gens,
        width,
        x.dtype,
        hidden,
        lengths.dtype,
        tuple(tables.shape[1:]),
        id(manager),
        manager.get_latent_state_buffer(attention.layer_idx).data_ptr(),
        manager.get_index_state_buffer(attention.layer_idx).data_ptr(),
    )
    graph = graphs.graphs.get(key)
    if graph is not None:
        x_in.copy_(x)
        lengths_in.copy_(lengths)
        tables_in.copy_(tables)
        graph.replay()
        return out
    result = attention.generation_partial(x, step)
    static = StepSchedule(
        num_contexts=0,
        num_ctx_tokens=0,
        num_generations=num_gens,
        gen_tokens_per_request=width,
        ctx_cu_seqlens=[0],
        cached_lens=[],
        kv_lens=lengths_in,
        block_tables=tables_in,
        metadata=step.metadata,
    )

    def body() -> None:
        out.copy_(attention.generation_partial(x_in, static))

    graphs.capture(key, body)
    return result


class DecodeTarget:
    """Generation-only steps under TP. Steps of up to 128 rows (fewer on a device that holds
    fewer of the fused kernel's clusters) fuse each sublayer's TP all-reduce into the mHC
    boundary after it; larger ones run the one-shot or NCCL all-reduce, then ``Mhc.fused_hc``."""

    def __init__(self, core: "Glm53FlashFp8Sm10xTp4Core") -> None:
        self.core = core
        self.comm = core.comm
        # The fused boundary is compiled for four ranks and stores through the all-reduce
        # workspace's peer pointers.
        fusable = (
            self.comm.tp_size == _FUSED_BOUNDARY_WORLD
            and self.comm.peer_access
            and os.environ.get(_FUSED_BOUNDARY_ENV, "1") == "1"
        )
        self._fused_rows = _fused_boundary_rows(torch.cuda.current_device()) if fusable else 0

    def forward(
        self, step: StepSchedule, input_ids: torch.Tensor, attn_metadata: AttentionMetadata
    ) -> torch.Tensor:
        core = self.core
        comm = self.comm
        eps = core.dims.rms_eps
        layers = core.layers
        x = torch.nn.functional.embedding(input_ids, core.w.embed)
        fused = x.shape[0] <= self._fused_rows
        residual = _expand_streams(x, core.dims.hc_mult)
        post, comb, x = layers[0].hc_attn.pre_mapping(residual)
        x = flashinfer_rmsnorm(x, layers[0].input_norm, eps)
        for i, layer in enumerate(layers):
            if layer.is_kda:
                partial = layer.attention.partial(x, step, attn_metadata)
            else:
                partial = layer.attention.generation_partial(x, step)
            last = i + 1 == len(layers)
            if fused:
                # Between two fused boundaries comb holds the logits; the first boundary reads the
                # first pre-mapping's comb and the last one leaves a normalized comb for the final
                # post-mapping.
                residual, post, comb, x = self._fused_boundary(
                    partial, residual, post, comb, layer.hc_ffn, layer.post_norm, i > 0, not last
                )
            else:
                residual, post, comb, x = layer.hc_ffn.fused_hc(
                    comm.allreduce(partial), residual, post, comb, layer.post_norm, eps
                )
            del partial
            if fused and not last:
                nxt = layers[i + 1]
                # an engine step's experts are summed by the boundary
                residual, post, comb, x = self._fused_boundary(
                    layer.mlp.partial(x, unreduced=True),
                    residual,
                    post,
                    comb,
                    nxt.hc_attn,
                    nxt.input_norm,
                    True,
                    True,
                )
                continue
            mlp_out = comm.allreduce(layer.mlp.partial(x))
            if not last:
                nxt = layers[i + 1]
                residual, post, comb, x = nxt.hc_attn.fused_hc(
                    mlp_out, residual, post, comb, nxt.input_norm, eps
                )
            else:
                residual = layer.hc_ffn.post_mapping(mlp_out, residual, post, comb)
            del mlp_out
        return _collapse_streams(residual, core.w.final_norm, eps)

    def mtp_forward(
        self,
        step: StepSchedule,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        pick_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The MTP layer over generation rows under TP: eh_proj's row-parallel partial, then
        attention and FFN with plain residuals, each reduced once. With ``pick_rows`` everything
        after the attention runs on those rows only, and the output is those rows."""
        core = self.core
        comm = self.comm
        mtp = core.mtp
        eps = core.dims.rms_eps
        own_cols = _mtp_own_columns(core, input_ids, hidden_states)
        residual = comm.allreduce(_linear(own_cols, mtp.w.eh_proj))
        x = flashinfer_rmsnorm(residual, mtp.w.input_norm, eps)
        residual = residual + comm.allreduce(mtp.attention.generation_partial(x, step))
        if pick_rows is not None:
            residual = residual[pick_rows]
        x = flashinfer_rmsnorm(residual, mtp.w.post_norm, eps)
        residual = residual + comm.allreduce(mtp.mlp.partial(x))
        return flashinfer_rmsnorm(residual, mtp.w.head_norm, eps)

    def _fused_boundary(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        hc: Mhc,
        norm_weight: torch.Tensor,
        comb_logits_in: bool,
        comb_logits_out: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """What ``hc.fused_hc(allreduce(partial), residual, post, comb, norm_weight, eps)``
        returns, with the TP all-reduce of ``partial`` fused in; ``comb`` in and out holds the
        Sinkhorn input instead of its result where the flags say so (``MhcArBoundary``)."""
        rows, mult = residual.shape[0], hc.mult
        residual_out, post_out, comb_out, layer_input = mhc_ar_boundary(
            partial,
            self.comm.workspace,
            self.comm.tp_rank,
            residual.reshape(rows, mult, -1),
            post.reshape(rows, mult),
            comb.reshape(rows, mult, mult),
            hc.fn,
            hc.scale,
            hc.base,
            norm_weight,
            *hc.scalars(self.core.dims.rms_eps),
            comb_logits_in,
            comb_logits_out,
        )
        return residual_out.view_as(residual), post_out.view(rows, mult), comb_out, layer_input


def _linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` for a BF16 weight: ``low_m_bf16_gemm``, which takes its low-M kernels
    for the shapes and row counts it covers and cuBLAS otherwise."""
    rows = x.reshape(-1, x.shape[-1]).contiguous()
    return low_m_bf16_gemm(rows, weight).view(*x.shape[:-1], -1)


def _bf16_head(lm_head: nn.Module) -> bool:
    """Whether the head's logits keep its weight's dtype (BF16, on ``_linear``) rather than the
    FP32 accumulator of ``lm_head_output_dtype: float32``."""
    return getattr(lm_head, "output_dtype", None) in (None, lm_head.weight.dtype)


def _head_logits(x: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:
    """This rank's vocabulary shard of the logits of ``x`` in the head's output dtype. A BF16
    head runs ``_linear``; with ``lm_head_output_dtype: float32`` the shell head's GEMM stores
    the FP32 accumulator, so the logits are never rounded to BF16."""
    if _bf16_head(lm_head):
        return _linear(x, lm_head.weight)
    return lm_head.local_logits(x)


def _draft_logits(
    core: "Glm53FlashFp8Sm10xTp4Core", x: torch.Tensor, lm_head: nn.Module
) -> torch.Tensor:
    """This rank's vocabulary shard of the draft logits of ``x``: BF16 from the head's FP8 copy
    (``draft_lm_head_dtype: mxfp8``) for up to ``fp8_head_gemm``'s rows, the head's own logits
    otherwise."""
    if core.draft_head is not None and x.shape[0] <= _FP8_HEAD_MAX_ROWS:
        return fp8_head_gemm(x.contiguous(), *core.draft_head)
    return _head_logits(x, lm_head)


def _mtp_own_columns(
    core: "Glm53FlashFp8Sm10xTp4Core", input_ids: torch.Tensor, hidden_states: torch.Tensor
) -> torch.Tensor:
    """This rank's input columns of the MTP layer's row-parallel eh_proj:
    ``cat(enorm(embed(input_ids)), hnorm(hidden_states))[:, rank's quarter]``."""
    mtp = core.mtp
    eps = core.dims.rms_eps
    # The first two TP ranks own the embedding columns, the last two the hidden
    # columns. RMSNorm still reduces over all 4096 features of the selected half.
    half, shard = divmod(core.comm.tp_rank, core.comm.tp_size // 2)
    if half == 0:
        if (
            core.use_rejection_sampling
            and input_ids.is_cuda
            and input_ids.dim() == 1
            and core.w.embed.is_contiguous()
        ):
            # The worker leaves -1 in the unused tail of each verification window: those rows
            # embed token 0, and the sampler's accepted-token buffer is only read.
            inputs = window_embedding(input_ids.contiguous(), core.w.embed)
        else:
            if core.use_rejection_sampling:
                input_ids = input_ids.masked_fill(input_ids == -1, 0)
            inputs = torch.nn.functional.embedding(input_ids, core.w.embed)
        normalized = flashinfer_rmsnorm(inputs, mtp.w.enorm, eps)
    else:
        normalized = flashinfer_rmsnorm(hidden_states, mtp.w.hnorm, eps)
    return normalized.chunk(core.comm.tp_size // 2, dim=-1)[shard].contiguous()


class Glm53FlashFp8Sm10xTp4Core(DecoderModel):
    """The text decoder: this rank's weights, the layers built on them, and the per-step choice
    between the two targets."""

    def __init__(self, model_config: ModelConfig, text_config: PretrainedConfig) -> None:
        super().__init__(model_config)
        spec = model_config.spec_config
        mtp = spec is not None and spec.spec_dec_mode.is_mtp_one_model()
        self.text_config = text_config
        self.use_rejection_sampling = mtp and spec.use_rejection_sampling
        # draft_lm_head_dtype: mxfp8 gives the draft passes an FP8 copy of the head shard:
        # (codes, scales) of ``ops/quantization/fp8_head``, made at load and kept current by refit.
        self._fp8_draft_head = mtp and spec.draft_lm_head_dtype == "mxfp8"
        self.draft_head: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self.dims = Dims.from_config(
            text_config,
            model_config.mapping,
            mtp,
            model_config.moe_max_num_tokens or model_config.max_num_tokens,
        )
        self.w: Optional[_weights.ModelWeights] = None
        self.layers: list[_Layer] = []
        self.mtp: Optional[_Mtp] = None
        self.comm: Optional[_Comm] = None
        # The engine replays the decoder body without re-entering its forward.
        # Only the outer shell and the attention breaks read the live schedule.
        self._graph_step: Optional[StepSchedule] = None
        self._prefill: Optional[PrefillTarget] = None
        self._decode: Optional[DecodeTarget] = None
        # Read once: TRTLLM_MODELING_V2_VALIDATE asks the first forward to check the metadata
        # surface this target reads (``_check_step_contract``).
        self._contract_pending = step_contract_enabled()

    def load(self, weights: Mapping[str, Any], lm_head_weight: torch.Tensor) -> None:
        device = torch.device("cuda", torch.cuda.current_device())
        self.w = _weights.load_model_weights(weights, self.dims, lm_head_weight, device)
        if self._fp8_draft_head:
            self.draft_head = empty_head_copy(*lm_head_weight.shape, device)
            quantize_head_into(lm_head_weight, *self.draft_head)

    @torch.no_grad()
    def post_load_weights(self) -> None:
        """Build the layers and the two targets once the weights are real. Reached more than
        once (the shell and the loader's module walk), so it builds once. Streams and the
        collectives' workspaces are made here, not at construction: the engine constructs the
        model on the meta device, and a stream made inside a graph capture is not capturable."""
        if self._decode is not None:
            return
        assert self.w is not None, "post_load_weights before load_weights"
        dims = self.dims
        mapping = self.model_config.mapping
        self.comm = _Comm(mapping, self.model_config.max_num_tokens)
        aux = AuxStream()
        scratch = SparseAttentionScratch(dims)
        # decode_moe_engine's scratch for every MoE layer; expert parallelism does not run the kernel.
        engine_workspace = (
            None
            if len(dims.expert_ids) != dims.num_experts
            else new_decode_moe_engine_workspace(torch.device("cuda", torch.cuda.current_device()))
        )
        self.layers = []
        for i, w in enumerate(self.w.layers):
            if w.attention_kind == LINEAR_ATTENTION:
                attention = KdaLayer(w.attention, dims, i, aux)
            else:
                attention = MlaLayer(w.attention, dims, i, aux, scratch)
            mlp = (
                DenseMlp(w.mlp, dims, i)
                if w.mlp_kind == DENSE_MLP
                else MoeLayer(
                    w.mlp,
                    dims,
                    i,
                    aux,
                    engine_workspace=engine_workspace,
                    use_rejection_sampling=self.use_rejection_sampling,
                )
            )
            self.layers.append(
                _Layer(
                    i,
                    w.attention_kind,
                    attention,
                    mlp,
                    Mhc(w.hc_attn, dims),
                    Mhc(w.hc_ffn, dims),
                    w.input_norm,
                    w.post_norm,
                )
            )
        if self.w.mtp is not None:
            m = self.w.mtp
            layer = dims.mtp_layer
            self.mtp = _Mtp(
                m,
                MlaLayer(m.attention, dims, layer, aux, scratch),
                MoeLayer(
                    m.mlp,
                    dims,
                    layer,
                    aux,
                    engine_workspace=engine_workspace,
                    use_rejection_sampling=self.use_rejection_sampling,
                ),
            )
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)
        # Decode steps past decode_moe's rows run the tcgen05 MoE engine: compile it now, not at the
        # first such step (one kernel serves every row count).
        moe_layers = [layer.mlp for layer in self.layers if isinstance(layer.mlp, MoeLayer)]
        if moe_layers:
            moe_layers[0].precompile_decode_engine()
        if self.draft_head is not None:
            # A draft pass has one row per request; compile its kernels now rather than at the
            # first step of a new request count.
            config = self.model_config
            rows = max([config.max_batch_size or 0, *config.cuda_graph_batch_sizes])
            fp8_head_gemm.precompile(*self.draft_head, rows or _FP8_HEAD_MAX_ROWS)

    @torch.no_grad()
    def precompile_gemms(self, lm_head_weight: Optional[torch.Tensor]) -> None:
        """Compile the kernels of the small-M BF16 GEMMs and of the router GEMM for every row
        count their tables give a kernel: context chunks and the draft passes of mixed steps reach
        row counts that the warmup's decode graphs do not. ``lm_head_weight`` is a BF16 head's
        weight, or None."""
        weights = [] if lm_head_weight is None else [lm_head_weight]
        routers = []
        parts = [(layer.attention, layer.mlp) for layer in self.layers]
        if self.mtp is not None:
            parts.append((self.mtp.attention, self.mtp.mlp))
            weights.append(self.mtp.w.eh_proj)
        for attention, mlp in parts:
            if isinstance(attention, KdaLayer):
                kda = attention.w
                weights += [kda.proj, kda.qkv, kda.fa_ga_b, kda.o_proj]
            else:
                mla = attention.w
                weights += [
                    mla.inputs_bf16,
                    mla.qkv_a_bf16,
                    mla.index_kgw,
                    mla.index_q,
                    mla.q_b_bf16,
                    mla.o_bf16,
                ]
            if isinstance(mlp, MoeLayer):
                routers.append(mlp.w.router)
        low_m_bf16_gemm.precompile(weights)
        if routers:
            dsv3_router_gemm.precompile(routers[0].t())

    def select_target(self, attn_metadata: AttentionMetadata) -> "PrefillTarget | DecodeTarget":
        """A step with any context row is the prefill target's (mixed steps included); a
        generation-only step is the decode target's. One host int read, so a captured decode
        graph sees a constant."""
        if self._decode is None:
            self.post_load_weights()
        return self._decode if attn_metadata.num_contexts == 0 else self._prefill

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        assert inputs_embeds is None, "this text-only target embeds the input ids itself"
        target = self.select_target(attn_metadata)
        if self._contract_pending:
            self._check_step_contract(attn_metadata)
        step = self._graph_step or StepSchedule.build(attn_metadata)
        return target.forward(step, input_ids, attn_metadata)

    def _check_step_contract(self, attn_metadata: AttentionMetadata) -> None:
        """Opt-in first-forward fail-fast (``TRTLLM_MODELING_V2_VALIDATE``): every field of the
        engine-prepared metadata and every KV cache manager member the layers read must exist,
        so an upstream rename fails here rather than mid-forward. They are fixed at engine
        construction, so one check per instance is sound."""
        try:
            StepSchedule.build(attn_metadata)
            for name in ("seq_lens_cuda", "padded_num_tokens"):
                getattr(attn_metadata, name)
            for name in _HYBRID_FIELDS:
                getattr(attn_metadata.mamba_metadata, name)
            manager = attn_metadata.kv_cache_manager
            for name in _CACHE_MANAGER_MEMBERS:
                getattr(manager, name)
            cache = manager.mamba_layer_cache(next(x.index for x in self.layers if x.is_kda))
            # A disaggregated context server's manager allocates no verify replay caches.
            verifies = self.dims.mtp and not getattr(manager, "kda_context_only", False)
            for name in ("conv", "temporal") + (_KDA_REPLAY_FIELDS if verifies else ()):
                getattr(cache, name)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def mtp_forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        generation_graphs: Optional[PassGraphs] = None,
        pick_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The MTP layer on the metadata of this draft call: the worker rewrites the metadata
        in place between draft steps, so the target is chosen per call. ``generation_graphs``
        (a step with context rows) replay the generation rows' attention; ``pick_rows`` (the
        draft loop's first step) are the rows the layer returns, the part after the attention
        running on them only."""
        step = StepSchedule.build(attn_metadata)
        target = self.select_target(attn_metadata)
        if target is self._prefill:
            return target.mtp_forward(step, input_ids, hidden_states, generation_graphs, pick_rows)
        return target.mtp_forward(step, input_ids, hidden_states, pick_rows)

    def mtp_cache_state(self, attn_metadata: AttentionMetadata) -> tuple:
        """The addresses of the cache state the MTP layer's generation forward reads besides its
        inputs: the KV lengths, the GLM block tables and the layer's latent and indexer pools."""
        manager = attn_metadata.kv_cache_manager
        layer = self.dims.mtp_layer
        return (
            id(manager),
            attn_metadata.kv_lens_cuda.data_ptr(),
            attn_metadata.mamba_metadata.glm_block_tables.data_ptr(),
            manager.get_latent_state_buffer(layer).data_ptr(),
            manager.get_index_state_buffer(layer).data_ptr(),
        )


class _VocabParallelHead:
    """The shell's vocabulary-parallel LM head on this target's GEMMs: decode-sized products on
    ``low_m_bf16_gemm``, the rest on cuBLAS, this rank's vocabulary shard or, with
    ``gather_output``, every rank's shards rank-major. The speculative worker and the logits
    processor call it as they call the shell's head, whose TP attributes it carries."""

    def __init__(self, lm_head: nn.Module, comm: _Comm) -> None:
        self.lm_head = lm_head
        self.comm = comm
        self.tp_mode = lm_head.tp_mode
        self.gather_output = lm_head.gather_output
        self.padding_size = getattr(lm_head, "padding_size", 0)

    @property
    def weight(self) -> torch.Tensor:
        return self.lm_head.weight

    def __call__(
        self,
        hidden_states: torch.Tensor,
        gather_output: Optional[bool] = None,
        is_spec_decoding_head: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        local = _head_logits(hidden_states, self.lm_head)
        gather = self.gather_output if gather_output is None else gather_output
        if not gather:
            return local
        logits = self.comm.gather_vocab(local)
        # The last rank's shard is padded to the shard size; the padding is no vocabulary entry.
        return logits[..., : -self.padding_size] if self.padding_size else logits

    def widened(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``widen_logits_to_fp32(self(hidden_states))``, what the logits processor returns for this
        head, bit for bit: the gather writes the FP32 logits itself."""
        local = _head_logits(hidden_states, self.lm_head)
        if self.padding_size or local.dtype not in (torch.bfloat16, torch.float32):
            logits = self.comm.gather_vocab(local)
            return widen_logits_to_fp32(
                logits[..., : -self.padding_size] if self.padding_size else logits
            )
        return self.comm.gather_vocab(local, torch.float32)


class MTPLayer:
    """The checkpoint's MTP layer as the speculative worker drives it: ``__call__`` runs the
    layer (whose output is already ``shared_head.norm``-ed, unlike DeepSeek's) and
    ``shared_head`` projects it, without another norm, to this rank's vocabulary shard of
    the draft logits: through the head, or with ``draft_lm_head_dtype: mxfp8`` through the
    head's FP8 copy (``_draft_logits``). The worker gathers the vocabulary for rejection sampling
    and only the local maxima for greedy drafts. The draft loop's first step hands the rows it
    reads as ``pick_rows`` (``draft_layer_picks_rows``): the attention runs on every row, the FFN
    and the norms on those rows."""

    #: The layer takes ``pick_rows`` (``speculative.interface.draft_layer_picks_rows``).
    supports_pick_rows = True

    def __init__(self, core: Glm53FlashFp8Sm10xTp4Core) -> None:
        self.core = core

    def __call__(
        self,
        embed_tokens: Optional[torch.Tensor] = None,
        all_rank_num_tokens: Optional[list[int]] = None,
        input_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        hidden_states: Optional[torch.Tensor] = None,
        attn_metadata: Optional[AttentionMetadata] = None,
        spec_metadata: Optional[SpecMetadata] = None,
        pick_rows: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        graphs = kwargs.get(GENERATION_GRAPHS_KEY)
        del embed_tokens, all_rank_num_tokens, position_ids, kwargs  # NoPE; own embedding
        hidden_states = self.core.mtp_forward(
            input_ids, hidden_states, attn_metadata, graphs, pick_rows
        )
        if spec_metadata is not None:
            spec_metadata.maybe_capture_hidden_states(0, hidden_states, None)
        return hidden_states

    def shared_head(
        self,
        hidden_states: torch.Tensor,
        lm_head: nn.Module,
        attn_metadata: AttentionMetadata,
        return_context_logits: bool = False,
    ) -> torch.Tensor:
        if not return_context_logits:
            last = torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
            hidden_states = hidden_states[last]
        return _draft_logits(self.core, hidden_states, lm_head)


class DraftModel:
    """The container the speculative worker reaches the drafter through. ``embed_tokens``
    resolves through the core on every read: the container is built before the weights are."""

    def __init__(self, core: Glm53FlashFp8Sm10xTp4Core, lm_head: nn.Module) -> None:
        self.core = core
        self.mtp_layers = [MTPLayer(core)]
        self.lm_head = lm_head

    @property
    def embed_tokens(self) -> torch.Tensor:
        return self.core.w.embed


def _text_config(pretrained_config: PretrainedConfig) -> PretrainedConfig:
    return getattr(pretrained_config, "text_config", None) or pretrained_config


def _normalize_top_config(config: PretrainedConfig, text: PretrainedConfig) -> None:
    """Expose on the composite config the text fields the engine reads off it (capacity
    planning, the speculative metadata and the LM head), keeping values already there."""
    for name in ("num_hidden_layers", "hidden_size", "vocab_size"):
        if getattr(config, name, None) is None:
            setattr(config, name, int(getattr(text, name)))
    if getattr(config, "torch_dtype", None) is None:
        config.torch_dtype = getattr(text, "torch_dtype", None) or torch.bfloat16
    if getattr(config, "num_nextn_predict_layers", None) is None:
        config.num_nextn_predict_layers = int(getattr(text, "num_nextn_predict_layers", 0) or 0)


@disable_v2_by_default
@PrefillCudaGraph.supported(
    when=lambda f: f.backend == PrefillCudaGraphBackend.BREAKABLE and not f.attention_dp
)
class ModelingV2Glm53FlashFp8Sm10xTp4(
    DecoderModelForCausalLM[Glm53FlashFp8Sm10xTp4Core, PretrainedConfig]
):
    """GLM-5.3-Flash block-FP8, sm_100 / sm_103, tp4, text only."""

    #: The KDA layers reset a fresh request's recurrent state and conv window in their prefill
    #: only, so the engine must not run a one-token prompt as a decode row.
    resets_recurrent_state_in_context = True

    #: The engine's step-loop hooks: the one-model speculative sampler's tail bookkeeping without
    #: its no-op launches (a generation-only step's acceptance outputs are the result as they are).
    runtime_hooks = RuntimeHooks(spec_tail_bookkeep=True)

    def __init__(self, model_config: ModelConfig, *args: Any, **kwargs: Any) -> None:
        # ``route`` declines the same facts; this covers a direct construction.
        refused = fp8_model_refused(
            model_config, torch.cuda.get_device_capability(), pin_num_layers=False
        )
        if not model_config.disable_mm_encoder:
            refused.append("the vision encoder (only disable_mm_encoder)")
        if refused:
            raise ValueError(f"the block-FP8 glm5_next target does not run {'; '.join(refused)}")
        mapping = model_config.mapping
        config = model_config.pretrained_config
        text = _text_config(config)
        _normalize_top_config(config, text)
        super().__init__(
            Glm53FlashFp8Sm10xTp4Core(model_config, text),
            config=model_config,
            hidden_size=int(text.hidden_size),
            vocab_size=int(text.vocab_size),
        )
        self.text_config = text
        # device='cpu' keeps the constant real when the engine constructs on the meta device.
        self._mm_token_ids = torch.tensor(
            [int(config.image_token_id), int(config.video_token_id)],
            dtype=torch.int32,
            device="cpu",
        )
        self.spec_config = model_config.spec_config
        self.draft_model = None
        self.spec_worker = None
        self._head: Optional[_VocabParallelHead] = None
        self._refit: WeightRefit | None = None
        if self.model.dims.mtp:
            self.draft_model = DraftModel(self.model, self.lm_head)
            separate = should_use_separate_draft_kv_cache(self.spec_config)
            self.spec_worker = build_spec_worker(
                self.spec_config,
                model_config,
                mapping,
                use_separate_draft_kv_cache=separate,
                forward_state_key=self.model.mtp_cache_state,
                fallback=lambda: get_spec_worker(
                    self.spec_config, model_config, mapping, use_separate_draft_kv_cache=separate
                ),
            )
            self.spec_worker.set_draft_model(self.draft_model)
            self.spec_worker.set_target_model(self)
        logger.info(f"modeling_v2: {type(self).__name__} built")

    # -- engine contracts ----------------------------------------------------------------

    @property
    def mamba_metadata_cls(self) -> type[Glm5NextMamba2Metadata]:
        """The hybrid-cache metadata the engine prepares for this model: GLM block tables, KDA
        state indices and the context schedules ``schedule.StepSchedule`` reads."""
        return Glm5NextMamba2Metadata

    @property
    def multimodal_token_ids(self) -> torch.Tensor:
        """The image and video placeholder ids, which this text-only target never embeds."""
        return self._mm_token_ids

    def infer_max_seq_len(self) -> int:
        """The text config's context limit; the model has no RoPE (NoPE MLA, KDA)."""
        return int(self.text_config.max_position_embeddings)

    def set_guided_decoder(self, guided_decoder: CapturableGuidedDecoder) -> bool:
        if self.spec_worker is not None:
            return self.spec_worker.set_guided_decoder(guided_decoder)
        return False

    # -- weights -------------------------------------------------------------------------

    # The rollout worker can send BF16 HF tensors directly. Each rank quantizes its shard.
    supports_bf16_refit = True

    def pre_reload_weights(self) -> None:
        if self._refit is not None:
            self._refit.begin()

    def load_weights(
        self,
        weights: Mapping[str, Any],
        allow_partial_loading: bool = False,
        **kwargs: Any,
    ) -> None:
        """Load the initial checkpoint or update the existing operands in place."""
        assert self.lm_head.weight.dtype == torch.bfloat16, (
            f"the checkpoint's lm_head is BF16, the shell built {self.lm_head.weight.dtype}"
        )
        if self.model.w is None:
            if allow_partial_loading:
                raise ValueError("A GLM-5.3-Flash refit requires an initialized checkpoint")
            self.model.load(weights, self.lm_head.weight)
            return
        if self._refit is None:
            self._refit = WeightRefit(
                self.model.w, self.model.dims, self.lm_head.weight, self.model.draft_head
            )
        self._refit.load(weights, partial=allow_partial_loading)

    def post_load_weights(self) -> None:
        if self._refit is not None:
            self._refit.finalize()
        super().post_load_weights()
        self.model.post_load_weights()
        if self._head is None:
            self._head = _VocabParallelHead(self.lm_head, self.model.comm)
            if self.model.use_rejection_sampling:
                self.spec_worker.enable_draft_logits_gather_op(self.model.comm.gather_vocab)
            self.model.precompile_gemms(self.lm_head.weight if _bf16_head(self.lm_head) else None)

    # -- forward -------------------------------------------------------------------------

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_context_logits: bool = False,
        spec_metadata: Optional[SpecMetadata] = None,
        lora_params: Optional[dict] = None,
        **kwargs: Any,
    ) -> Union[torch.Tensor, dict[str, torch.Tensor]]:
        """One engine step. ``resource_manager`` stays inside ``**kwargs``, and ``position_ids``
        reaches the worker in the engine's ``[1, T]`` shape (the worker squeezes it itself).

        A step padded for a prefill CUDA graph or attention-DP peers (``padded_num_tokens``,
        neither of which this deployment runs) is cut back to its ``num_tokens`` rows before
        the decoder, as the built-in model cuts its output. The breakable prefill graph runs
        row-local work and collectives at the bucket size; only live rows advance the cache.
        Context logits go through the shell's ``LMHead``, whose bounded context-logits plan
        the logits processor applies."""
        multimodal = kwargs.get("multimodal_params") or []
        assert not any(
            p is not None and has_multimodal_input(p.multimodal_data) for p in multimodal
        ), "this target serves text only"
        graph = attn_metadata.num_contexts > 0 and is_in_breakable_cuda_graph()
        if graph:
            self.model._graph_step = StepSchedule.build(attn_metadata)
        elif attn_metadata.padded_num_tokens is not None:
            num_tokens = attn_metadata.num_tokens
            input_ids = input_ids[:num_tokens]
            if position_ids is not None:
                position_ids = position_ids[..., : attn_metadata.num_tokens]
        try:
            if graph:
                self.model._prefill.prepare_graph(self.model._graph_step, input_ids.shape[0])
            hidden = self.model(
                attn_metadata=attn_metadata,
                input_ids=input_ids,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
            )
        finally:
            if graph:
                self.model._graph_step = None
        if graph and attn_metadata.padded_num_tokens is not None:
            n = attn_metadata.num_tokens
            input_ids, hidden = input_ids[:n], hidden[:n]
            if position_ids is not None:
                position_ids = position_ids[..., :n]
        head = self._head
        if self.spec_worker is None:
            if return_context_logits:
                head = self.lm_head
            return self.logits_processor.forward(hidden, head, attn_metadata, return_context_logits)
        gather_ids = spec_metadata.gather_ids
        # A generation-only step verifies every row, in order (each request's window).
        verify = (
            hidden
            if attn_metadata.num_contexts == 0 and gather_ids.shape[0] == hidden.shape[0]
            else hidden[gather_ids]
        )
        logits = self.spec_worker.target_logits(
            verify,
            head,
            self.logits_processor,
            attn_metadata,
            spec_metadata,
            self.draft_model,
        )
        return self.spec_worker(
            input_ids=input_ids,
            position_ids=position_ids,
            hidden_states=hidden,
            logits=logits,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=self.draft_model,
            resource_manager=kwargs.get("resource_manager"),
        )
