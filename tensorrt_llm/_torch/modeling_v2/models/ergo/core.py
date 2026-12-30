# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared decoder, step logic, and model shell for Ergo MXFP4 on SM103.

The 256 routed experts are split over an EP group of every rank. The sharding of everything
else is derived from the engine's `Mapping`, in one of two forms:

* attention TP (four or eight ranks in one node, or eight over two four-GPU nodes of one
  NVLink domain): the heads, the dense block and the shared expert are split over the TP
  group, and every rank holds every token;
* attention DP (four or eight ranks in one node, or eight or sixteen over four-GPU nodes):
  every rank holds whole attention, dense and shared-expert weights and its own requests.

The native KV pool supports BF16 and FP8. Mixed storage uses E4M3 for global layers only.

Per layer, on an fp32 residual stream `h`, under attention TP:

    x  = rmsnorm(h, attention_norm)                          -> bf16
    q, k, v = x @ wqkv^T                                     this rank's heads
    q, k = rmsnorm per head (q_norm, k_norm)                 fp32 weights, back to bf16
    q, k = rope(q, k)                                        local layers only
    a  = attention(q, k, v)                                  window 512 on local layers
    o  = allreduce(a @ wo^T)                                 partial sums over attention TP
    h  = sigmoid(s) * rmsnorm(o, post_attention_norm) + g(s) * h

    x  = rmsnorm(h, ffn_norm)                                -> bf16
    f  = feed-forward(x)
    h  = sigmoid(s) * rmsnorm(f, post_ffn_norm) + g(s) * h

Layer `i` is global (full causal attention, no positions) when `(i + 1) % 4 == 0` and local
(RoPE, the newest 512 keys) otherwise. The feed-forward is one dense block
`(relu(x @ up^T))^2 @ down^T` on the leading layer and, on every other layer, the routed
experts plus one shared expert:

    ids, w = router(x)                                       identical on every rank
    r  = sum over this rank's routes of w * rmsnorm(expert(x), expert scale)
    s  = (relu(x @ shared_up^T))^2 @ shared_down^T           this rank's intermediate units
    r, s = allreduce([r; s])                                 one message of 2 T rows
    f  = r + rmsnorm(s, shared scale)                        -> bf16

The dense block and the shared expert are split over the TP group along their intermediate
dimension, so their outputs are partial sums like the attention's. The shared expert's partial
rides in the routed experts' all-reduce: it is normalized after the sum, so the two halves of
the message stay separate rows.

On eligible TP steps, `ergo_collective_join` and `ergo_collective_experts` fuse the reduction
with the gated residual update and normalization. Other TP steps sum the partials before
the residual join. They use `comm/allreduce` within a node and `ergo_mnnvl_sum` across nodes.

Each chain of elementwise and reduction steps above is one kernel of the family's `ops/`. A
residual join also writes the pre-norm the next sublayer reads (`ergo_gated_residual`, and
`ergo_feed_forward_join` for a MoE layer, which adds the normalized shared expert first), so
a layer makes two passes over the stream. The q and k norms run in place on the projection's
output (`ergo_qk_norm`), the activation in place on its input (`ergo_relu2`), the router is
one kernel from the logits (`ergo_router`), and the experts' entry normalizes and sums a
token's routes into the collective's message (`ergo_mxfp4_experts`). For CUDA graphs with
at most 16 rows, `ergo_mm` uses a small-batch GEMM. TP16 decode uses a CTA cluster for
nine router rows. TEP8 can project the shared expert and router together.
Other router projections use dot products for up to 15 rows and cuBLAS
for larger inputs.

Under attention DP each rank owns its requests, including all their KV heads. The dense
block and the shared expert run on that rank. An eight-rank context worker can distribute
global attention by KV head when the histories are uneven. The owner collects the heads
before the output projection. The routed experts use all-gather and reduce-scatter by default.
On one NVLink fabric, DEP16 verification and large DEP8 context batches can send rows directly to expert owners.

Speculative decoding is the engine's standalone DSpark: a drafter checkpoint of its own and
the engine's worker, which verifies, accepts and drafts after this forward (the shell is a
`SpecDecOneEngineForCausalLM` that completes the drafter's config before the engine builds it).
The ModelCore's part is three things. A generation request arrives as `max_draft_len + 1`
rows, which the attention op is told. The residual stream after each layer the drafter
conditions on goes to the worker's capture buffer, which holds it in bf16. And the drafter
embeds its anchor and mask tokens with this model's embedding, `embed_tokens`.

The family declares its shared weights in weights.py.
"""

from __future__ import annotations

import functools
import os
import platform
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, NamedTuple

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends.fmha.phased import get_spec_decoding_position_offsets
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import MoeLoadBalancer, PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._router_index import step_contract_enabled
from tensorrt_llm._torch.modeling_v2.catalog.attention.fused_qk_norm_rope import fused_qk_norm_rope
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import (
    QM_FP8_KV_CACHE,
    thop_attention,
)
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import allreduce, allreduce_group_args
from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import mnnvl_workspace_args
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
from tensorrt_llm._torch.models.modeling_speculative import (
    SpecDecOneEngineForCausalLM,
    external_drafter_config_kwargs,
    get_draft_model,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.runtime_hooks import DEFAULT_RUNTIME_HOOKS
from tensorrt_llm._utils import get_hf_rope_theta, mpi_comm, mpi_disabled
from tensorrt_llm.functional import AllReduceFusionOp
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode, PrefillCudaGraphBackend
from tensorrt_llm.quantization.mode import QuantAlgo

from . import weights as _weights
from .cache_layout import GlobalAttention, GlobalAttentionPaths, global_e4m3_layer_specs
from .cache_manager import ErgoKVCacheManager
from .kernels.paged_verify_launch import QUERY_ROWS
from .ops.activation.ergo_relu2 import ergo_relu2
from .ops.attention.ergo_qk_norm import ergo_qk_norm
from .ops.comm.ergo_collective_join import (
    ExpertShard,
    ergo_collective_experts,
    ergo_collective_join,
)
from .ops.comm.ergo_mnnvl_sum import ergo_mnnvl_sum
from .ops.comm.ergo_reduce_scatter import ergo_reduce_scatter
from .ops.gemm.ergo_decode_projection import DecodeProjectionPlan, ergo_decode_projection
from .ops.gemm.ergo_mm import SMALL_ROWS, ergo_mm
from .ops.moe.ergo_mxfp4_experts import ergo_mxfp4_experts
from .ops.moe.ergo_replica_slots import MAX_REPLICA_ROWS, ergo_balanced_slots, ergo_replica_router
from .ops.moe.ergo_router import DOT_ROWS, ergo_prefill_router, ergo_router, ergo_router_logits
from .ops.moe.ergo_shared_context_experts import ergo_shared_context_experts
from .ops.moe.ergo_shared_route import ergo_shared_route
from .ops.residual.ergo_gated_residual import (
    PERSISTENT_JOIN_MIN_ROWS,
    ergo_feed_forward_join,
    ergo_gated_residual,
    ergo_gated_residual_for_experts,
    ergo_prenorm,
    gate_coefficients,
)
from .placement import replica_assignments
from .prefill_attention import LayerAttention, PrefillAttentionReplay

if TYPE_CHECKING:
    from types import SimpleNamespace, TracebackType

    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
    from tensorrt_llm._torch.pyexecutor.forward_progress import LayerProgress
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager
    from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, TorchLlmArgs

    from .kernels.collective_residual_plan import CollectiveResidualPlan
    from .kernels.replica_router import BalancedSlotPlan
    from .kernels.routed_experts import DecodeExpertPlan
    from .kernels.small_projection import SharedProjectionPlan
    from .ops.moe.context_experts import ContextExperts, DecodeExperts
    from .ops.moe.decode_placement import DecodePlacement
    from .ops.moe.expert_placement import ExpertPlacement
    from .ops.moe.online_replicas import OnlineReplicas
    from .ops.residual.ergo_gated_residual import VerifyResidualPlan
    from .paged_attention import PagedGlobalAttention as AggregateGlobalAttention


_ALLREDUCE_SUM = int(AllReduceFusionOp.NONE)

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
    # In-kernel RoPE is disabled here; the rope_* values below are inert placeholders, not this model's rope config.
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

# Bound the gathered path's per-route workspace while keeping the expert GEMMs large
# enough to fill a 128-row tile. Direct dispatch uses the exchange's per-source capacity.
_MOE_MAX_ROWS = 16384
_PREFILL_PDL_MAX_ROWS = 512

# A decode step is one row a request, or under speculative decoding the anchor and the draft
# tokens of one request. The largest step each entry's kernel for such a step is certified
# at is the entry's own constant: `SMALL_ROWS` of `ergo_mm`, `DOT_ROWS` of
# `ergo_router_logits`.
_SMALL_GEMM_ROWS = SMALL_ROWS
_ROUTER_DOT_ROWS = DOT_ROWS


class LayerWeights(NamedTuple):
    """One decoder layer's weights at this rank's share, as the views the ops read (`.t()` for
    the `[out, in]` GEMM operands), with the gate coefficients derived from the residual
    scales. The feed-forward fields of the kind a layer does not have are None."""

    is_local: bool
    norm1: torch.Tensor
    qkv: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    o: torch.Tensor
    post_attn_norm: torch.Tensor
    attn_branch: torch.Tensor
    attn_residual: torch.Tensor
    norm2: torch.Tensor
    post_ffn_norm: torch.Tensor
    ffn_branch: torch.Tensor
    ffn_residual: torch.Tensor
    dense_up: torch.Tensor | None
    dense_down: torch.Tensor | None
    router: torch.Tensor | None
    router_bias: torch.Tensor | None
    owner: ExpertShard | None
    slots: ExpertShard | None
    shared_up: torch.Tensor | None
    shared_down: torch.Tensor | None
    shared_norm: torch.Tensor | None


class ExpertStep(NamedTuple):
    """The residual writes quantized inputs directly to the selected expert workspace.
    `forward` takes a layer's weights, `x`, `h`, the next norm and the layer's index."""

    inputs: tuple[torch.Tensor, torch.Tensor]
    forward: Callable[
        [LayerWeights, torch.Tensor, torch.Tensor, torch.Tensor, int],
        tuple[torch.Tensor, torch.Tensor],
    ]


def _layer_views(
    w: nn.ParameterDict, d: SimpleNamespace, is_local: list[bool]
) -> list[LayerWeights]:
    layers = []
    for i in range(d.num_layers):
        dense = i < d.num_dense
        attn_branch, attn_residual = gate_coefficients(w[f"l{i}_post_attn_scale"])
        ffn_branch, ffn_residual = gate_coefficients(w[f"l{i}_post_ffn_scale"])

        def moe(name: str, i: int = i, dense: bool = dense) -> torch.Tensor | None:
            return None if dense else w[f"l{i}_{name}"]

        slots = (
            None
            if dense
            else ExpertShard(
                *(w[f"l{i}_{k}"] for k in ("fc1_w", "fc1_s", "fc2_w", "fc2_s", "expert_norm"))
            )
        )
        owner = (
            ExpertShard(*(v[: d.local_experts] for v in slots))
            if slots is not None and d.local_slots > d.local_experts
            else slots
        )
        layers.append(
            LayerWeights(
                is_local=is_local[i],
                norm1=w[f"l{i}_norm1"],
                qkv=w[f"l{i}_qkv"].t(),
                q_norm=w[f"l{i}_q_norm"],
                k_norm=w[f"l{i}_k_norm"],
                o=w[f"l{i}_o"].t(),
                post_attn_norm=w[f"l{i}_post_attn_norm"],
                attn_branch=attn_branch,
                attn_residual=attn_residual,
                norm2=w[f"l{i}_norm2"],
                post_ffn_norm=w[f"l{i}_post_ffn_norm"],
                ffn_branch=ffn_branch,
                ffn_residual=ffn_residual,
                dense_up=w[f"l{i}_dense_up"].t() if dense else None,
                dense_down=w[f"l{i}_dense_down"].t() if dense else None,
                router=moe("router"),
                router_bias=moe("router_bias"),
                owner=owner,
                slots=slots,
                shared_up=None if dense else w[f"l{i}_shared_up"].t(),
                shared_down=None if dense else w[f"l{i}_shared_down"].t(),
                shared_norm=moe("shared_norm"),
            )
        )
    return layers


class _TargetSetup(AbstractContextManager["_TargetSetup"]):
    """Report local plan failures before the next collective.

    The block must contain no collective that a failing rank can skip.
    """

    def __init__(self, core: ErgoDecoder) -> None:
        from tensorrt_llm._torch.distributed.mnnvl_memory import TpMnnvlMemory

        mapping = core.model_config.mapping
        self._comm = (
            TpMnnvlMemory.get_comm(mapping)
            if mapping.world_size > 1 and core.w["final_norm"].is_cuda
            else None
        )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._comm is None:
            return
        status = None if exc is None else f"{type(exc).__name__}: {exc}"
        outcomes = self._comm.allgather(status)
        # The failing rank propagates its original exception and traceback.
        if exc is None:
            for rank, failure in enumerate(outcomes):
                if failure is not None:
                    raise RuntimeError(f"Ergo target setup failed on rank {rank}: {failure}")


def prepare_expert_exchange(
    core: ErgoDecoder, enabled: bool, max_rows: int
) -> NVLinkOneSided | None:
    """Select the same transport on each rank before the first capture."""
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import nvlink_domain_error
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import (
        SYNC_PROTOCOL_ENV,
        NVLinkOneSided,
    )

    config = core.model_config
    mapping = config.mapping
    comm = MnnvlMemory.get_comm(mapping)
    # The DEP16 and DEP32 generation workers verify through the sentinel protocol; DEP8 prefills.
    verify = mapping.moe_ep_size in (16, 32)
    supported = (
        enabled
        and config.use_cuda_graph == verify
        and platform.machine().lower() == "aarch64"
        and comm.Get_size() == mapping.moe_ep_size in (8, 16, 32)
        and comm.Get_rank() == mapping.moe_ep_rank == mapping.tp_rank == mapping.rank
        and config.moe_tactic is None
        and not config.use_low_precision_moe_combine
        and os.environ.get("TLLM_FAULT_TOLERANCE_MODE") != "1"
        and not any(
            config.extra_attrs.get(k) is not None
            for k in ("wide_ep_ft_ep_group_health", "ep_group_health")
        )
        and os.environ.get("TRTLLM_FORCE_COMM_METHOD", "NVLINK_ONE_SIDED").upper()
        == "NVLINK_ONE_SIDED"
        and os.environ.get(SYNC_PROTOCOL_ENV, "auto").lower()
        in ("auto", "sentinel" if verify else "fence")
        and not os.environ.get("TRTLLM_NVLINK_ONE_SIDED_A2A_WORKSPACE_MB")
        and (not verify or torch.ops.trtllm.moe_a2a_sentinel_available())
    )
    votes = comm.allgather((supported, max_rows))
    # Every peer must allocate the same number of slots for each source rank.
    if not all(ready and rows == max_rows for ready, rows in votes):
        return None
    reason, _ = nvlink_domain_error(comm)
    if reason is not None:
        return None
    d = core.dims
    exchange = NVLinkOneSided(
        mapping,
        num_slots=d.num_experts,
        top_k=d.top_k,
        max_num_tokens_per_rank=max_rows,
        hidden_size=d.hidden,
        dtype=d.dtype,
        payload_in_workspace=not verify,
        sentinel_payload_format="MXFP8" if verify else None,
    )
    if verify and not all(comm.allgather(exchange.sentinel_max_tokens >= max_rows)):
        exchange.destroy()
        return None
    return exchange


def _tp_sum(core: "ErgoDecoder") -> Callable[[torch.Tensor], torch.Tensor]:
    """The plain all-reduce over this mapping's TP group, chosen once.

    Inside one node the IPC workspace of `comm/allreduce` carries it. When the group spans
    trays that workspace cannot reach the other tray, and the multi-node NVLink one does.
    The returned function passes every argument of the op at the call; what it closes over is
    fixed for the life of the mapping.
    """
    mapping = core.model_config.mapping
    if core.dims.attn_tp == 1:
        # Attention DP: every rank holds its own tokens and whole projections, so the
        # attention, dense and shared-expert outputs are already complete.
        return lambda x: x
    if mapping.is_multi_node():
        # Building the workspace is collective over the group. The largest message is a MoE
        # layer's: the routed and the shared partial sums of a full step, 2 T rows.
        mnnvl = mnnvl_workspace_args(
            mapping,
            max_rows=2 * core.model_config.max_num_tokens,
            hidden=core.checkpoint.hidden_size,
            dtype=core.dims.dtype,
        )

        def across_trays(x: torch.Tensor) -> torch.Tensor:
            return ergo_mnnvl_sum(
                x,
                comm_buffer=mnnvl["comm_buffer"],
                buffer_flags=mnnvl["buffer_flags"],
                world=mnnvl["world"],
            )

        return across_trays

    group = allreduce_group_args(mapping)

    def tp_sum(x: torch.Tensor) -> torch.Tensor:
        return allreduce(
            x,
            None,
            None,
            scale=None,
            bias=None,
            workspace=group["workspace"],
            group=group["group"],
            strategy=group["strategy"],
            op=_ALLREDUCE_SUM,
            eps=0.0,
            trigger_completion_at_end=False,
            process_group=group["process_group"],
            rank=group["rank"],
        )

    return tp_sum


class _TargetEmbedding(nn.Module):
    """The token embedding as the module a drafter shares with its target: `embed_tokens(ids)`.

    Rows come out in the compute dtype, the dtype of the hidden states the drafter reads. The
    weight table is held in a tuple, which keeps it out of this module's registry: the
    ModelCore owns it.
    """

    def __init__(self, weights: nn.ParameterDict, dtype: torch.dtype) -> None:
        super().__init__()
        self._weights = (weights,)
        self._dtype = dtype

    @property
    def weight(self) -> torch.Tensor:
        return self._weights[0]["embed"]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # DSpark allows a mask token id of `vocab_size`, which the engine looks up before it
        # puts the trained mask row in its place: an id outside the table gives a zero row.
        inside = (input_ids >= 0) & (input_ids < self.weight.shape[0])
        rows = nn.functional.embedding(input_ids * inside, self.weight)
        return rows.masked_fill(~inside.unsqueeze(-1), 0).to(self._dtype)


class ErgoDecoder(DecoderModel):
    _shared_group: list[int] | None = None
    # Empty expert slots per rank after its own experts, which the decode placement fills.
    _decode_replicas = 0
    _mixed_global = False
    # The progress that both step targets report (RuntimeHooks.late_context_schedule).
    layer_progress: LayerProgress | None = None

    def __init__(
        self,
        model_config: ModelConfig,
        *,
        step_targets: tuple[type[LayerTarget], type[LayerTarget]] | None = None,
        prepare_global_attention: Callable[["ErgoDecoder"], GlobalAttentionPaths] | None = None,
    ) -> None:
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        if cfg is None:
            raise ValueError("Ergo needs a checkpoint configuration")
        self.checkpoint = cfg
        m = model_config.mapping

        # The layout facts this ModelCore is written for. Each one changes which ranks hold
        # which rows, heads or experts, so running through would compute a plausible wrong
        # answer rather than fail. Routing admits only this layout; these restate it where
        # the code depends on it.
        assert m.enable_attention_dp or m.attn_tp_size == m.tp_size, (
            f"attention TP {m.attn_tp_size} differs from TP {m.tp_size}"
        )
        assert not getattr(m, "enable_lm_head_tp_in_adp", False), (
            "lm_head TP under attention DP is not implemented"
        )
        assert m.moe_tp_size == 1, (
            "an expert's output is normalized before the routes are summed, so an expert "
            f"cannot be split over MoE TP {m.moe_tp_size}"
        )
        assert m.moe_ep_size == m.tp_size, (
            f"experts are split over EP {m.moe_ep_size} inside TP {m.tp_size}; they must match"
        )
        assert m.moe_cluster_size == 1, (
            f"moe_cluster_size {m.moe_cluster_size} is not implemented; it must be 1"
        )
        kv_algo = model_config.quant_config.kv_cache_quant_algo
        assert kv_algo in (None, QuantAlgo.FP8), (
            f"unsupported KV algo {kv_algo}; the pool holds bf16 or fp8-e4m3"
        )
        # What the attention op is told the pool holds. Over an fp8 pool it stores K and V
        # as e4m3 at scale 1.0 and attends over what it reads back.
        self.quant_mode = QM_FP8_KV_CACHE if kv_algo == QuantAlgo.FP8 else 0
        assert getattr(cfg, "global_attention_scale", None) is None, (
            f"global_attention_scale {cfg.global_attention_scale} is not implemented; "
            "the config must leave it unset"
        )
        assert getattr(cfg, "moe_load_balance_strategy", "deepseek") == "deepseek", (
            f"moe_load_balance_strategy {cfg.moe_load_balance_strategy!r} is not implemented: "
            "the router adds router_bias to the scores it chooses by, the 'deepseek' strategy"
        )
        assert getattr(cfg, "moe_expert_output_rms_norm", True), (
            "moe_expert_output_rms_norm false is not implemented: every expert's output is "
            "normalized"
        )

        # Where Transformers 5 keeps it: `rope_theta`, or `rope_parameters` once the config holds
        # a rope dict. `route()` declines a config that declares none.
        self.theta = get_hf_rope_theta(cfg)
        self.window = int(cfg.local_attention_window)
        every = int(cfg.global_attention_every_n_layers)
        self.is_local = [(i + 1) % every != 0 for i in range(cfg.num_hidden_layers)]
        self._targets = step_targets or (PlainPrefillTarget, PlainDecodeTarget)
        self._prepare_global_attention = prepare_global_attention
        if prepare_global_attention is not None:
            self._declare_global_storage()

        self.dims = _weights.MODEL_WEIGHTS.dims(self, self._shared_group, self._decode_replicas)
        self.w = _weights.MODEL_WEIGHTS.declare(self.dims)
        # The engine balances static replicas only; the decode target moves online ones itself.
        if model_config.moe_load_balancer is not None and not self.dims.online_replicas:
            from tensorrt_llm._torch.modeling_v2.eplb.eplb import EplbLayer, EplbSlots

            slots = EplbSlots.from_assignments(
                replica_assignments(m.moe_ep_size, self.dims.local_experts),
                self.dims.num_experts,
                m.moe_ep_size,
                m.moe_ep_rank,
            )
            for _ in range(self.dims.num_dense, self.dims.num_layers):
                EplbLayer.register(slots, self.dims.top_k)
        # What a drafter looks up on its target; unused without speculative decoding.
        self.embed_tokens = _TargetEmbedding(self.w, self.dims.dtype)

        # Attention DP: the ranks whose tokens the MoE round trip gathers, and the
        # communicator side of its allgather and reduce-scatter (under MPI the plain symbols,
        # with MPI disabled the `_pg` symbols over the TP process group, which spans them).
        self.attention_dp = bool(m.enable_attention_dp)
        self.rank = m.rank
        self.dp_group = list(range(m.world_size))
        self.dp_process_group = (
            m.tp_group_pg.boxed() if mpi_disabled() and self.attention_dp else None
        )

        # A rank with no context can run decode while its peers prefill. Both targets must
        # use the same reduction for gathered experts, including ranks with zero local rows.
        self.dp_reduce_scatter: Callable[..., torch.Tensor] = (
            functools.partial(ergo_reduce_scatter, rank=self.rank)
            if self.attention_dp and self._mixed_global
            else reducescatter
        )

        # The executor finds checkpointable communication on model modules.
        self.comm: NVLinkOneSided | None = None
        self._prefill: "LayerTarget | None" = None
        self._decode: "LayerTarget | None" = None
        self._decode_experts: DecodeExperts | None = None
        self._expert_placement: ExpertPlacement | None = None
        self._decode_placement: DecodePlacement | None = None

    def _declare_global_storage(self) -> None:
        cfg = self.checkpoint
        self.model_config.set_kv_cache_layer_specs(
            global_e4m3_layer_specs(
                layers=cfg.num_hidden_layers,
                global_every=cfg.global_attention_every_n_layers,
                window=self.window,
                kv_heads=cfg.num_key_value_heads,
                q_heads=cfg.num_attention_heads,
                head_dim=cfg.head_dim,
            )
        )

    def prepare_targets(self) -> None:
        """Build both targets from materialized weights before the shell configures DSpark."""
        tp_sum = _tp_sum(self)
        with _TargetSetup(self):
            prefill, decode = self._build_targets(tp_sum)
        decode.prepare_communication()
        if decode._collective is not None:
            self.add_module("_row_exchange", decode._collective.whole_rows)
        self._prefill, self._decode = prefill, decode

    @property
    def online_replicas(self) -> OnlineReplicas | None:
        """The online expert replicas that the decode target moves between steps, or None."""
        return None if self._decode is None else self._decode._replicas

    @property
    def decode_placement(self) -> DecodePlacement | None:
        """The placement that moves routed experts between steps, or None."""
        return self._decode_placement

    def _build_targets(self, tp_sum: Callable) -> tuple[LayerTarget, LayerTarget]:
        layers = _layer_views(self.w, self.dims, self.is_local)
        prefill, decode = self._targets
        if self._prepare_global_attention is None:
            return prefill(self, layers, tp_sum), decode(self, layers, tp_sum)
        if not issubclass(prefill, PagedTarget) or not issubclass(decode, PagedTarget):
            raise TypeError("Paged attention needs a paged prefill and decode target")
        paths = self._prepare_global_attention(self)
        return (
            prefill(self, layers, tp_sum, bind_attention=paths.bind_prefill),
            decode(self, layers, tp_sum, bind_attention=paths.bind_generation),
        )

    def _select_target(self, attn_metadata: AttentionMetadata) -> "LayerTarget":
        """Which Target runs this step.

        One host-side integer read and nothing else: a decode-only CUDA graph is a per-capture
        constant environment. A mixed batch -- context and generation rows in one step -- goes
        to prefill, so prefill is the general case and decode the specialization that may
        assume it has no context rows.
        """
        return self._decode if attn_metadata.num_contexts == 0 else self._prefill

    def prefill_step(
        self,
        md: TrtllmAttentionMetadata,
        spec_metadata: DFlashSpecMetadata | None,
    ) -> AbstractContextManager[None]:
        target = self._prefill if md.num_contexts else None
        if isinstance(target, StagedPrefillTarget) and is_in_breakable_cuda_graph():
            return target.prepare(md, spec_metadata)
        return nullcontext()

    def _context_exchange(
        self, md: TrtllmAttentionMetadata, rows: int, sizes: list[int] | None
    ) -> tuple[ContextExperts | None, list[list[int]] | None]:
        """The context worker can select a common exchange schedule across both step targets."""
        return None, None

    def _dp_sizes(self, md: TrtllmAttentionMetadata, num_tokens: int) -> list[int] | None:
        """Every rank's row count for the MoE round trip under attention DP, or None when the
        ranks hold equal counts and both collectives run in their uniform form. None without
        attention DP.

        Under decode CUDA graphs the engine pads every rank to the captured batch size, so
        the counts are equal and a capture never holds a vector of counts.
        """
        if not self.attention_dp:
            return None
        counts = [int(n) for n in md.all_rank_num_tokens]
        assert len(counts) == len(self.dp_group), (
            f"all_rank_num_tokens has {len(counts)} entries for {len(self.dp_group)} ranks"
        )
        assert counts[self.rank] == num_tokens, (
            f"rank {self.rank} holds {num_tokens} rows but all_rank_num_tokens says "
            f"{counts[self.rank]} ({counts}); the collectives would gather the wrong split"
        )
        return None if len(set(counts)) == 1 else counts

    def forward(
        self,
        attn_metadata: TrtllmAttentionMetadata,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """Route the step, and nothing else."""
        return self._select_target(attn_metadata).forward(attn_metadata, *args, **kwargs)


def _rows_per_generation(
    md: TrtllmAttentionMetadata, spec_metadata: DFlashSpecMetadata | None
) -> int:
    """Query rows of every generation request in this step: 1, or under speculative decoding
    the anchor plus the draft tokens the target verifies. Host integers, constant per graph.

    The attention op takes one count for the whole step, so the requests must agree on it.
    """
    gen_seqs = md.num_seqs - md.num_contexts
    if gen_seqs <= 0:
        return 1
    gen_rows = md.num_tokens - md.num_ctx_tokens
    rows = gen_rows // gen_seqs
    assert rows * gen_seqs == gen_rows, (
        f"{gen_rows} generation rows do not divide over {gen_seqs} generation requests: a "
        "per-request draft length cannot be expressed to the attention call"
    )
    assert spec_metadata is not None or rows == 1, (
        f"{rows} rows per generation request without speculative decoding"
    )
    return rows


def _padding_slots(
    spec_metadata: DFlashSpecMetadata | None, requests: int
) -> tuple[torch.Tensor, int] | None:
    """The step's per-request sampler slots and the slot of CUDA-graph padding requests. The
    engine publishes `dummy_slot_row` only with a slot table that it rewrites every step."""
    if spec_metadata is None or spec_metadata.is_ragged_verify:
        return None
    slots, dummy = spec_metadata.batch_slot_ids, spec_metadata.dummy_slot_row
    if slots is None or dummy <= 0 or slots.numel() < requests:
        return None
    return slots[:requests], dummy


def _static_experts(feature: MoeLoadBalancer) -> bool:
    return feature.mode == "static" and feature.moe_ep_size in (8, 16)


@MoeLoadBalancer.supported(when=_static_experts)
class LayerTarget:
    """One execution path of the ModelCore: prefill (the general case: context rows, and
    possibly generation rows beside them) or decode (no context rows). The decode Target passes
    the attention op zero context rows as a constant; the prefill Target reads the counts from
    the step's metadata. A step with no context rows gets the same values from either."""

    _decode: bool
    _single_request_prefill = False
    _bind_context_batch = False
    # Full-head context-only steps normalize q/k per four-row tile and k-head group.
    _group_context_qk = False
    _use_prefill_experts = False
    _verify_residual: VerifyResidualPlan | None = None
    _use_row_join = False
    # Short MoE joins fold the expert route reduction at every token count they serve.
    _fold_short_joins = False
    # Short collective joins launch with programmatic dependent launch.
    _pdl_short_joins = False
    # TP8 MoE joins send the shared expert's partial before the routed rows exist.
    _early_shared_joins = False
    # Folding joins read their routing ids, weights and expert norms before the PDL wait.
    _fold_preload = False
    # Early short TP8 MoE joins multicast the routed partial to every rank.
    _oneshot_routed = False
    # Shared-memory carveout percent of the short collective joins (0 keeps the driver's choice).
    _join_carveout = 0
    # Whole-row joins hint the weights of the projections after them into L2.
    _row_prefetch = False
    # Captured Q/K norms launch with programmatic dependent launch.
    _pdl_qk_norm = False
    # Global layers hand the q/k norm to the attention's KV append launch.
    _fold_global_qk_norm = False
    # Uniform verify steps of four-row q/k norm tiles hand it there as well.
    _fold_verify_qk_norm = False
    # The decode target moves online expert replicas between steps.
    _online_replicas = False
    _pdl_join_rows = range(0)
    _balance_rows = range(0)
    _verify_rows = range(0)
    # Verification steps whose sliding attention normalizes and rotates the raw local rows itself.
    _fused_sliding_rows: frozenset[int] = frozenset()
    # Decode expert launches of at most this many rows let CTAs claim their units dynamically.
    _short_expert_rows = 0

    def __init__(
        self,
        core: ErgoDecoder,
        layers: list[LayerWeights],
        tp_sum: Callable[[torch.Tensor], torch.Tensor],
        *,
        mixed_global: bool = False,
    ) -> None:
        self.core = core
        decode = self._decode
        # Off unless TRTLLM_MODELING_V2_VALIDATE asks for it; read once here rather than per
        # forward.
        self._contract_pending = step_contract_enabled()
        # `TRTLLM_ENABLE_PDL`, the engine's switch for programmatic dependent launch, read once
        # here: a step reads no environment variable.
        self._enable_pdl = get_env_enable_pdl()
        cfg = core.checkpoint
        d = core.dims
        if decode and d.online_replicas and not self._online_replicas:
            raise ValueError(
                "Online expert replicas run only on the paged TP8 generation and TP16 decode targets"
            )
        w = core.w
        device = w["final_norm"].device
        mapping = core.model_config.mapping
        self._bind_context_batch = self._bind_context_batch or (
            not decode
            and not core.attention_dp
            and device.type == "cuda"
            and mapping.tp_size == mapping.world_size in (4, 8)
            and mapping.gpus_per_node == 4
            and d.dtype == torch.bfloat16
            and (d.heads_q, d.heads_kv, cfg.head_dim) in ((16, 2, 128), (8, 1, 128))
        )
        # Mixed storage and explicit expert replicas select the specialized TP kernels.
        specialized = mixed_global or d.replica_offset is not None
        self._fuse_local_rope = (
            specialized
            and not core.attention_dp
            and (mapping.world_size, d.heads_q) in ((8, 8), (16, 4))
            and mapping.gpus_per_node == 4
            and (d.heads_kv, cfg.head_dim, core.theta) == (1, 128, 1_000_000.0)
            and d.dtype == torch.bfloat16
        )
        # Fixed here: every prefill step of the context worker carries context rows only.
        self._context_qk_groups = (
            self._group_context_qk
            and core.attention_dp
            and (d.heads_q, d.heads_kv, cfg.head_dim, d.dtype) == (64, 8, 128, torch.bfloat16)
            and core.theta == 1_000_000.0
        )
        self._decode_expert_plan = None
        self._dp_verify_experts: Callable[..., torch.Tensor] | None = None
        self._replica_plan = None
        self._balance_plan: tuple[BalancedSlotPlan, DecodeExpertPlan] | None = None
        # Online replicas: their per-layer tables, and the balancer of joint-routed short steps.
        self._replicas: OnlineReplicas | None = None
        self._short_balance: BalancedSlotPlan | None = None
        self._router_plan = None
        self._router_logits: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor] = (
            ergo_router_logits
        )
        self._shared_stream = None
        self._router_stream = None
        self._projections: DecodeProjectionPlan | None = None
        self._shared_projection: SharedProjectionPlan | None = None
        self._collective = None
        self._build_collective: Callable[[], CollectiveResidualPlan] | None = None
        self._row_join = None
        self._collective_rows = 0
        self._expert_rank = mapping.moe_ep_rank
        self._expert_ranks = mapping.moe_ep_size
        # TEP8 expert launches load every route id in one round before building their tile tables.
        self._preload_expert_ids = mapping.world_size == 8
        if (
            specialized
            and decode
            and not core.attention_dp
            and (mapping.world_size, d.local_experts) in ((8, 32), (16, 16))
            and mapping.gpus_per_node == 4
            and device.type == "cuda"
            and (d.hidden, d.inter, d.top_k) == (8192, 4096, 8)
        ):
            from .kernels.routed_experts import DecodeExpertPlan

            self._decode_expert_plan = DecodeExpertPlan.build(
                device,
                d.local_experts,
                enable_pdl=self._enable_pdl,
                short_rows=self._short_expert_rows,
                preload_ids=self._preload_expert_ids,
            )
            short_replicas = d.replica_offset is not None and (
                not self._balance_rows or (self._enable_pdl and core.model_config.use_cuda_graph)
            )
            if short_replicas and not self._balance_rows:
                self._prepare_short_replicas(device)
            if mapping.tp_size == mapping.moe_ep_size and d.dtype == torch.bfloat16:
                from .kernels.collective_residual_plan import CollectiveResidualPlan

                offset = 0 if short_replicas else d.expert_offset
                local = d.local_slots if short_replicas else d.local_experts
                self._build_collective = functools.partial(
                    CollectiveResidualPlan.build,
                    mapping,
                    cfg.rms_norm_eps,
                    offset,
                    local,
                    enable_pdl=self._enable_pdl,
                    short_pdl=self._pdl_short_joins,
                    fold_all=self._fold_short_joins,
                    early_shared=self._early_shared_joins,
                    fold_preload=self._fold_preload,
                    oneshot_routed=self._oneshot_routed,
                    short_carveout=self._join_carveout,
                    row_prefetch=self._row_prefetch,
                    whole_rows=self._use_row_join
                    and d.replica_offset is not None
                    and d.local_slots > d.local_experts
                    and core.model_config.use_cuda_graph
                    and not mpi_disabled()
                    and mpi_comm().Get_size() == mapping.tp_size
                    and mpi_comm().Get_rank() == mapping.tp_rank,
                )
                self._short_replicas = short_replicas
        self._tp16_prefill = False
        if self._single_request_prefill:
            self._prepare_prefill_experts(device)
        self._prefill_sms = (
            torch.cuda.get_device_properties(device).multi_processor_count
            if not decode
            and ((mixed_global and self._use_prefill_experts) or self._tp16_prefill)
            and mapping.gpus_per_node == 4
            and device.type == "cuda"
            else 0
        )

        self._quantized_join_min_rows = (
            (1 if self._tp16_prefill else PERSISTENT_JOIN_MIN_ROWS)
            if self._prefill_sms and d.hidden == 8192 and d.dtype == torch.bfloat16
            else None
        )
        self._layers = layers
        self._layer_progress = core.layer_progress
        self._tp_sum = tp_sum
        # fused_qk_norm_rope requires valid q/k norm weight tensors even when is_qk_norm=False,
        # where the values are unused.
        self._no_qk_norm = torch.zeros(cfg.head_dim, dtype=d.dtype, device=device)
        # The MoE kernel's three output-scale operands; MXFP4 weights with MXFP8 activations
        # leave them at 1.
        ones = torch.ones(d.local_slots, dtype=torch.float32, device=device)
        self._scale_ones = ones[: d.local_experts]
        self._slot_ones = ones
        # The fp8 pool's write and read scales, both 1.0: the kernels dereference them
        # whenever the pool is quantized. None over a bf16 pool.
        fp8_pool = core.quant_mode == QM_FP8_KV_CACHE
        self._kv_scale_orig_quant = (
            torch.ones(1, dtype=torch.float32, device=device) if fp8_pool else None
        )
        self._kv_scale_quant_orig = (
            torch.ones(1, dtype=torch.float32, device=device) if fp8_pool else None
        )
        # Per-layer operands: the q and k norm weights as one `[2, head_dim]` table, and the
        # pre-norm weight that follows each layer (the next layer's, or the final norm's).
        self._qk_weight = [
            torch.stack([L.q_norm.reshape(-1), L.k_norm.reshape(-1)]).float().contiguous()
            for L in layers
        ]
        self._next_norm = [L.norm1 for L in layers[1:]] + [w["final_norm"]]

    def prepare_communication(self) -> None:
        """Connect peers only after all ranks finish their local setup."""
        if self._build_collective is None:
            return
        self._collective = self._build_collective()
        self._collective_rows = self._collective.max_tokens
        if self._short_replicas:
            self._collective_rows = min(self._collective_rows, MAX_REPLICA_ROWS)
        if self._collective.whole_rows is not None:
            self._row_join = self._collective.for_balanced_slots()

    def _prepare_short_replicas(self, device: torch.device) -> None:
        from .kernels.replica_router import ReplicaRouterPlan
        from .kernels.routed_experts import DecodeExpertPlan

        self._replica_plan = DecodeExpertPlan.build(
            device,
            self.core.dims.local_slots,
            enable_pdl=self._enable_pdl,
            short_rows=self._short_expert_rows,
            preload_ids=self._preload_expert_ids,
        )
        self._router_plan = ReplicaRouterPlan.build(
            device, self._expert_ranks, self._enable_pdl, self.core.dims.online_replicas
        )

    def _replica_rows(self, layer: int) -> tuple[torch.Tensor, ...]:
        """The replica table and statistics row the balancers read under online replicas."""
        return () if self._replicas is None else self._replicas.rows(layer)

    def _route_ready(
        self, joint: SharedProjectionPlan, rows: int
    ) -> tuple[torch.Tensor, int] | None:
        """The ready count of a joint routing launch of `rows` rows, if `_moe_feed_forward` runs a
        balanced slot assignment after it."""
        if (self._balance_plan is not None and rows in self._balance_rows) or (
            self._short_balance is not None and 0 < rows <= MAX_REPLICA_ROWS
        ):
            return joint.route_ready(rows)
        return None

    def _bind_expert_step(
        self,
        rows: int,
        spec_metadata: DFlashSpecMetadata | None,
        padding: tuple[torch.Tensor, int] | None,
    ) -> ExpertStep | None:
        """Optionally bind a verification schedule for a uniform batch across all ranks.
        `padding` (`_padding_slots`) keeps padding requests' rows out of the expert exchange."""
        return None

    def _expert_join_sms(self, rows: int, captured: bool, dp_sizes: list[int] | None) -> int:
        if self._quantized_join_min_rows is not None and rows >= self._quantized_join_min_rows:
            return self._prefill_sms
        return 0

    def _prepare_prefill_experts(self, device: torch.device) -> None:
        """Layouts with a separate prefill plan build it before the first step."""

    def _overlap_shared(
        self,
        num_tokens: int,
        dp_sizes: list[int] | None,
        captured: bool,
        collective: CollectiveResidualPlan | None,
    ) -> bool:
        return False

    def _check_step_contract(self, md: TrtllmAttentionMetadata) -> None:
        """Opt-in first-forward fail-fast, run when TRTLLM_MODELING_V2_VALIDATE asks for it:
        the metadata fields this Target consumes must exist (they are private trtllm surface).
        Calling `step_args` is the check -- it reads every field this Target consumes, so a
        rename upstream surfaces here rather than mid-forward."""
        if not self._contract_pending:
            return
        try:
            self.step_args(md)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def _step_attention(self, md: TrtllmAttentionMetadata) -> tuple[Callable, Callable]:
        """Global and sliding attention, in layer-kind order."""
        return thop_attention, thop_attention

    def _bind_layer_attention(
        self,
        md: TrtllmAttentionMetadata,
        spec_metadata: DFlashSpecMetadata | None,
    ) -> LayerAttention:
        self._check_step_contract(md)
        step = self.step_args(md)
        attention = self._step_attention(md)
        width = _rows_per_generation(md, spec_metadata)
        core = self.core
        full_window = md.max_seq_len
        head_dim = core.checkpoint.head_dim
        fixed = dict(
            num_heads=core.dims.heads_q,
            num_kv_heads=core.dims.heads_kv,
            head_size=head_dim,
            attention_sinks=None,
            predicted_tokens_per_seq=width,
            quant_mode=core.quant_mode,
            kv_scale_orig_quant=self._kv_scale_orig_quant,
            kv_scale_quant_orig=self._kv_scale_quant_orig,
            **step,
            **_CALL_CONSTANTS,
        )
        local_step = None
        if attention[1] is thop_attention and (
            (self._tp16_prefill and md.num_contexts == 1)
            or (
                self._bind_context_batch
                and 0 < md.num_contexts == md.num_seqs
                and not md.is_cuda_graph
            )
        ):
            local_step = thop_attention.bind_context(attention_window_size=core.window, **fixed)

        def attend(qkv: torch.Tensor, out: torch.Tensor, layer: int, **extra) -> torch.Tensor:
            local = self._layers[layer].is_local
            if local and local_step is not None:
                return local_step(qkv, out, layer)
            return attention[local](
                q=qkv,
                output=out,
                local_layer_idx=layer,
                attention_window_size=core.window if local else full_window,
                **fixed,
                **extra,
            )

        return attend

    def _body_attention(
        self, md: TrtllmAttentionMetadata, spec_metadata: DFlashSpecMetadata | None
    ) -> LayerAttention:
        return self._bind_layer_attention(md, spec_metadata)

    def _projected_attention(
        self, md: TrtllmAttentionMetadata, x: torch.Tensor, positions: torch.Tensor
    ) -> LayerAttention | None:
        """Optional step binding that consumes the normalized rows directly."""
        return None

    def _project(
        self, x: torch.Tensor, weight: torch.Tensor, name: str, captured: bool, pdl: bool
    ) -> torch.Tensor:
        if self._projections is None:
            return ergo_mm(x, weight, _SMALL_GEMM_ROWS, captured, pdl)
        return ergo_decode_projection(x, weight, name, self._projections, captured, pdl)

    def _activate(self, up: torch.Tensor, pdl: bool) -> torch.Tensor:
        if pdl and (self._tp16_prefill or self._projections is not None):
            return ergo_relu2(up, enable_pdl=True)
        return ergo_relu2(up)

    def step_args(self, md: TrtllmAttentionMetadata) -> dict:
        """Project the prepared metadata onto thop_attention's explicit batch state, once per forward."""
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
            num_contexts=0 if self._decode else md.num_contexts,
            num_ctx_tokens=0 if self._decode else md.num_ctx_tokens,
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
            spec_decoding_position_offsets=get_spec_decoding_position_offsets(md),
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

    def forward(
        self,
        attn_metadata: TrtllmAttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        lora_params: dict | None = None,
        spec_metadata: DFlashSpecMetadata | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """The decoder stack on an fp32 residual stream `h`.

        A residual join and the pre-norm after it are one kernel, so the stream `h` and the
        next sublayer's input `x` come out of each join together.
        """
        core = self.core
        cfg = core.checkpoint
        d = core.dims
        eps = cfg.rms_norm_eps
        head_dim = cfg.head_dim
        dtype = d.dtype

        pos = torch.reshape(position_ids, [-1])

        if inputs_embeds is None:
            h = nn.functional.embedding(input_ids, core.w["embed"])
        else:
            h = inputs_embeds
        h = h.float()
        num_tokens = h.shape[0]
        short_join = self._collective if 0 < num_tokens <= self._collective_rows else None
        attn_out = torch.empty([num_tokens, d.q_width], dtype=dtype, device=h.device)
        dp_sizes = core._dp_sizes(attn_metadata, num_tokens)
        context_plan, context_chunks = (
            core._context_exchange(attn_metadata, num_tokens, dp_sizes)
            if core.comm is not None
            else (None, None)
        )
        # MV2-EXCEPTION(target): without the overlap loop, no executor event would move the experts
        if context_plan is not None and core._expert_placement is not None:
            # Every rank takes the native exchange at the same steps, so placements change together.
            core._expert_placement.step()
        # A step the engine runs for a CUDA graph: the warm-up forwards and the capture.
        captured = attn_metadata.is_cuda_graph
        # A step above one native launch quantizes into its own rows; each launch copies its part.
        expert_output = (
            context_plan.inputs(num_tokens)
            if context_plan is not None and len(context_chunks) == 1
            else None
        )
        expert_join_sms = (
            context_plan.num_sms
            if context_plan is not None
            else self._expert_join_sms(num_tokens, captured, dp_sizes)
        )
        if core.attention_dp and self._prefill_sms and context_chunks is None:
            # All-gather needs the other ranks' rows before quantization.
            expert_join_sms = 0
        pdl = self._enable_pdl and (not self._tp16_prefill or num_tokens <= _PREFILL_PDL_MAX_ROWS)
        join_options = {"enable_pdl": True} if self._tp16_prefill and pdl else {}
        # The collective and MXFP8 joins have their own dependency modes.
        attn_opts = join_options
        if captured and pdl and self._collective is not None and num_tokens in self._pdl_join_rows:
            attn_opts = {"enable_pdl": True}
        uniform_verify = (
            captured
            and num_tokens in self._verify_rows
            and not attn_metadata.num_contexts
            and not attn_metadata.is_spec_dec_tree
            and num_tokens == attn_metadata.num_seqs * QUERY_ROWS
        )
        expert_opts = attn_opts
        expert_step = None
        # An exchange of local rows routes the rows of CUDA-graph padding requests to no expert.
        padding = _padding_slots(spec_metadata, attn_metadata.num_seqs) if uniform_verify else None
        if uniform_verify and expert_join_sms and pdl:
            if dp_sizes is None:
                expert_step = self._bind_expert_step(num_tokens, spec_metadata, padding)
            if expert_step is not None:
                expert_output = expert_step.inputs
            if self._verify_residual is not None:
                expert_opts = {**attn_opts, "verify_plan": self._verify_residual}
        projections = self._projections if captured and num_tokens == QUERY_ROWS else None
        x = ergo_prenorm(h, self._layers[0].norm1, eps, dtype, **join_options)
        projected = self._projected_attention(attn_metadata, x, pos)
        attention = projected or self._body_attention(attn_metadata, spec_metadata)
        # Full-head context and verification batches share Q/K weights and RoPE frequencies.
        group_qk_rows = self._context_qk_groups or (
            core.attention_dp
            and (d.heads_q, d.heads_kv, head_dim, d.dtype) == (64, 8, 128, torch.bfloat16)
            and core.theta == 1_000_000.0
            and uniform_verify
        )
        fuse_local_rope = self._fuse_local_rope or group_qk_rows
        fold_qk_norm = self._fold_global_qk_norm or (
            self._fold_verify_qk_norm and uniform_verify and group_qk_rows
        )
        # Raw rows need fused local RoPE: the separate RoPE below would rotate them before the plan does.
        raw_local_rows = (
            fuse_local_rope and uniform_verify and num_tokens in self._fused_sliding_rows
        )
        # The joint projection keeps the full-grid exchange off concurrent auxiliary streams.
        whole_rows = (
            uniform_verify
            and pdl
            and self._row_join is not None
            and self._balance_plan is not None
            and num_tokens in self._balance_rows
            and self._shared_projection is not None
            and num_tokens in self._shared_projection.route_rows
        )
        try:
            for i, L in enumerate(self._layers):
                collective = self._row_join if whole_rows and L.router is not None else short_join
                # --- attention
                if projected is not None:
                    attn_out = projected(x, attn_out, i)
                else:
                    qkv = self._project(x, L.qkv, "qkv", captured, pdl)
                    extra = {}
                    if fold_qk_norm and not L.is_local:
                        # The attention's KV append launch normalizes q and k first.
                        extra = dict(qk_norm=(self._qk_weight[i], eps))
                    elif L.is_local and raw_local_rows:
                        extra = dict(qk_norm=(self._qk_weight[i], eps), rope=(pos, core.theta))
                    else:
                        qkv = ergo_qk_norm(
                            qkv,
                            self._qk_weight[i],
                            eps,
                            d.heads_q,
                            d.heads_kv,
                            head_dim,
                            position_ids=pos if L.is_local and fuse_local_rope else None,
                            base=core.theta,
                            group_rows=group_qk_rows,
                            enable_pdl=captured and pdl and self._pdl_qk_norm,
                            head_groups=self._context_qk_groups,
                        )
                    if L.is_local and not fuse_local_rope:
                        qkv = fused_qk_norm_rope(
                            qkv,
                            num_heads_q=d.heads_q,
                            num_heads_k=d.heads_kv,
                            num_heads_v=d.heads_kv,
                            head_dim=head_dim,
                            rotary_dim=head_dim,
                            eps=eps,
                            q_weight=self._no_qk_norm,
                            k_weight=self._no_qk_norm,
                            base=core.theta,
                            is_neox=False,
                            position_ids=pos,
                            is_qk_norm=False,
                        )
                    attn_out = attention(qkv, attn_out, i, **extra)
                partial = self._project(attn_out, L.o, "o", captured, pdl)
                if projections is not None and L.router is not None:
                    projections.prefetch(num_tokens, L.shared_up, L.router, L.shared_down)
                expert_input = None
                # Whole-row joins bring the next projections' weights into L2 under their exchange.
                hint = (
                    collective is not None and collective is self._row_join and self._row_prefetch
                )
                if collective is not None:
                    operands = (
                        collective,
                        partial,
                        h,
                        L.post_attn_norm,
                        L.attn_branch,
                        L.attn_residual,
                        L.norm2,
                    )
                    if L.router is None:
                        h, x = ergo_collective_join(*operands)
                    else:
                        # Only the joint and shared-down CTAs that start after the join read late.
                        late = ()
                        if hint:
                            late = self._shared_projection.late_weights(
                                num_tokens,
                                collective.spare_row_ctas(False, num_tokens),
                                L.shared_up,
                                L.router,
                                L.shared_down,
                            )
                        h, x, data, scales = ergo_collective_join(
                            *operands, quant=True, l2_prefetch=late
                        )
                        expert_input = (data, scales)
                else:
                    o = self._tp_sum(partial)
                    if L.router is not None and expert_join_sms:
                        h, x, data, scales = ergo_gated_residual_for_experts(
                            o,
                            h,
                            L.post_attn_norm,
                            L.attn_branch,
                            L.attn_residual,
                            L.norm2,
                            eps,
                            expert_join_sms,
                            expert_output=expert_output,
                            **expert_opts,
                        )
                        expert_input = (data, scales)
                    else:
                        h, x = ergo_gated_residual(
                            o,
                            h,
                            L.post_attn_norm,
                            L.attn_branch,
                            L.attn_residual,
                            L.norm2,
                            eps,
                            dtype,
                            prefill_sms=self._prefill_sms,
                            **(
                                attn_opts
                                if not L.is_local and L.router is not None
                                else join_options
                            ),
                        )
                # --- feed-forward
                next_norm = self._next_norm[i]
                if L.dense_up is not None:
                    up = self._activate(
                        ergo_mm(x, L.dense_up, _SMALL_GEMM_ROWS, captured, pdl), pdl
                    )
                    f = ergo_mm(up, L.dense_down, _SMALL_GEMM_ROWS, captured, pdl)
                    if collective is not None:
                        h, x = ergo_collective_join(
                            collective,
                            f,
                            h,
                            L.post_ffn_norm,
                            L.ffn_branch,
                            L.ffn_residual,
                            next_norm,
                        )
                    else:
                        h, x = ergo_gated_residual(
                            self._tp_sum(f),
                            h,
                            L.post_ffn_norm,
                            L.ffn_branch,
                            L.ffn_residual,
                            next_norm,
                            eps,
                            dtype,
                            prefill_sms=self._prefill_sms,
                            **join_options,
                        )
                    del up, f
                elif expert_step is not None:
                    h, x = expert_step.forward(L, x, h, next_norm, i)
                else:
                    prefetch = None
                    if projections is not None and i + 1 < len(self._layers):
                        nxt = self._layers[i + 1]
                        prefetch = functools.partial(
                            projections.prefetch, num_tokens, nxt.qkv, nxt.o
                        )
                    h, x = self._moe_feed_forward(
                        L,
                        x,
                        h,
                        next_norm,
                        num_tokens,
                        dp_sizes,
                        captured,
                        expert_input,
                        collective,
                        prefetch,
                        context_chunks,
                        context_plan,
                        layer=i,
                        padding=padding,
                        l2_prefetch=(self._layers[i + 1].qkv,)
                        if hint and i + 1 < len(self._layers)
                        else (),
                    )
                # The drafter conditions on the residual stream after this layer, before any norm.
                if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                    spec_metadata.maybe_capture_hidden_states(i, h)
                if self._layer_progress is not None:
                    self._layer_progress.on_layer(i, len(self._layers))
        finally:
            if projections is not None:
                projections.finish()
        # The last join's pre-norm is the final norm.
        return x

    def _moe_feed_forward(
        self,
        L: LayerWeights,
        x: torch.Tensor,
        h: torch.Tensor,
        next_norm: torch.Tensor,
        num_tokens: int,
        dp_sizes: list[int] | None,
        captured: bool,
        expert_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        collective: CollectiveResidualPlan | None = None,
        prefetch: Callable[[], None] | None = None,
        context_chunks: list[list[int]] | None = None,
        context_plan: ContextExperts | None = None,
        *,
        layer: int,
        padding: tuple[torch.Tensor, int] | None = None,
        l2_prefetch: tuple[torch.Tensor, ...] = (),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A MoE layer's feed-forward sublayer for its input `x` `[T, H]` and the stream `h`:
        the next stream and the next sublayer's input. `dp_sizes` is `_dp_sizes` of the step.
        `captured` is whether the step runs for a CUDA graph. `layer` is the index of `L`.
        `padding` (`_padding_slots`) keeps padding requests' rows out of an expert exchange."""
        core = self.core
        cfg = core.checkpoint
        d = core.dims
        eps = cfg.rms_norm_eps
        dtype = d.dtype

        pdl = self._enable_pdl and (not self._tp16_prefill or num_tokens <= _PREFILL_PDL_MAX_ROWS)
        group = core._shared_group
        joint = self._shared_projection if captured and pdl else None
        if joint is not None and num_tokens not in joint.route_rows:
            joint = None
        # The fused context exchange requires full device residency on every rank.
        side = self._shared_stream if joint is None and context_plan is None else None
        if group is not None and (core.comm is None or self._dp_verify_experts is None):
            # Serialize the pair and world collectives when both use NCCL.
            side = None
        if side is not None and not self._overlap_shared(
            num_tokens, dp_sizes, captured, collective
        ):
            side = None
        # Fork both projections from the same normalized rows. The experts only
        # need the router's result. The shared branch joins at the residual.
        router_stream = self._router_stream if captured and side is not None else None
        main = None
        if side is not None:
            main = torch.cuda.current_stream(x.device)
            if router_stream is not None:
                router_stream.wait_stream(main)
            side.wait_stream(main)
        routes = None
        shared = None
        # The joint routing launch's ready count, which the balanced slot assignment must consume.
        ready = None
        fused_prefill = self._tp16_prefill and num_tokens > 0
        # The native context exchange runs the shared expert inside its expert launch.
        if context_plan is None:
            with torch.cuda.stream(side) if side is not None else nullcontext():
                sizes = None
                shared_input = x
                if group is not None:
                    sizes = [dp_sizes[r] for r in group] if dp_sizes is not None else None
                    shared_input = allgather(x, sizes, group)
                up = (
                    L.shared_up
                    if joint is not None
                    else self._project(shared_input, L.shared_up, "shared_up", captured, pdl)
                )
                del shared_input
                if fused_prefill:
                    ids, weights, up = ergo_prefill_router(
                        x,
                        L.router,
                        L.router_bias,
                        cfg.moe_routed_scaling_factor,
                        up,
                        enable_pdl=pdl,
                    )
                    routes = (ids, weights)
                elif joint is None:
                    up = self._activate(up, pdl)
                if joint is not None:
                    # The joint projection activates the shared units. One launch then projects
                    # them down and routes the logits.
                    ready = self._route_ready(joint, num_tokens)
                    shared, ids, weights = ergo_shared_route(
                        x,
                        up,
                        L.router,
                        L.shared_down,
                        L.router_bias,
                        cfg.moe_routed_scaling_factor,
                        joint,
                        ready=ready is not None,
                    )
                    routes = (ids, weights)
                elif group is not None:
                    partial = cublas_mm(up, L.shared_down)
                    shared = ergo_reduce_scatter(
                        partial,
                        sizes,
                        group,
                        core.rank - group[0],
                        # Uniform G2 steps consume both BF16 contributions in the residual join.
                        defer_sum=side is not None and sizes is None and len(group) == 2,
                    )
                    del partial
                else:
                    shared = self._project(up, L.shared_down, "shared_down", captured, pdl)
        # The DP exchange routes local rows and sends each row to its expert owners.
        # Other DP steps route the gathered rows on every rank.
        exchange = context_chunks is not None or (
            side is not None and self._dp_verify_experts is not None and core.comm is not None
        )
        if core.attention_dp and not exchange:
            x_route = allgather(x, dp_sizes, core.dp_group, core.dp_process_group)
        else:
            x_route = x
        route_rows = x_route.shape[0]
        # Under attention TP a step within the bound is one call, and the experts' entry writes
        # the shared rows behind its sums: the routed partial sums and the shared partial
        # output, one message.
        append = shared if not core.attention_dp and route_rows <= _MOE_MAX_ROWS else None
        expert, plan, ones = L.owner, self._decode_expert_plan, self._scale_ones
        offset, local = d.expert_offset, d.local_experts
        if routes is not None:
            ids, weights = routes
        else:
            with torch.cuda.stream(router_stream) if router_stream is not None else nullcontext():
                logits = self._router_logits(x_route, L.router, _ROUTER_DOT_ROWS)
                if self._replica_plan is not None and 0 < route_rows <= MAX_REPLICA_ROWS:
                    ids, weights = ergo_replica_router(
                        logits,
                        L.router_bias,
                        cfg.moe_routed_scaling_factor,
                        self._expert_rank,
                        self._router_plan,
                        *self._replica_rows(layer),
                    )
                    expert, plan, ones = L.slots, self._replica_plan, self._slot_ones
                    offset, local = 0, d.local_slots
                else:
                    # Only an exchange of local rows can tell this rank's padding requests apart.
                    # Gathered rows are every rank's: they are placed and not counted.
                    placement = core._decode_placement
                    ids, weights = ergo_router(
                        logits,
                        L.router_bias,
                        d.top_k,
                        cfg.moe_routed_scaling_factor,
                        padding=padding if exchange and context_chunks is None else None,
                        placement=None if placement is None else placement.rows(layer, exchange),
                    )
                    if core._expert_placement is not None:
                        ids = core._expert_placement.route(layer, ids, context_plan is not None)
            if router_stream is not None and main is not None:
                # The next use of this private stream waits on the main stream,
                # including the consumers of these temporary routing tensors.
                main.wait_stream(router_stream)
        if self._balance_plan is not None and captured and route_rows in self._balance_rows:
            assignment, plan = self._balance_plan
            ids = ergo_balanced_slots(
                ids, self._expert_rank, assignment, *self._replica_rows(layer), ready=ready
            )
            expert, ones = L.slots, self._slot_ones
            offset, local = 0, d.local_slots
        elif (
            routes is not None
            and self._short_balance is not None
            and 0 < route_rows <= MAX_REPLICA_ROWS
        ):
            # Joint-routed short steps hand replicated experts over on the replica plan's 8-row tiles.
            ids = ergo_balanced_slots(
                ids,
                self._expert_rank,
                self._short_balance,
                *self._replica_rows(layer),
                tile=8,
                ready=ready,
            )
            expert, plan, ones = L.slots, self._replica_plan, self._slot_ones
            offset, local = 0, d.local_slots
        if expert is None:
            raise ValueError("A routed layer requires expert weights on every rank")
        if collective is not None:
            return ergo_collective_experts(
                collective,
                plan,
                expert_input,
                ids,
                weights,
                expert,
                shared,
                L.shared_norm,
                h,
                L.post_ffn_norm,
                L.ffn_branch,
                L.ffn_residual,
                next_norm,
                shared_stream=side,
                prefetch=prefetch,
                l2_prefetch=l2_prefetch,
            )
        # Only the TP append consumes the shared rows inside the expert op.
        run_experts: Callable[..., torch.Tensor] = (
            functools.partial(ergo_mxfp4_experts, append_stream=side)
            if side is not None and append is not None
            else ergo_mxfp4_experts
        )
        # With an exchange, this op dispatches local rows, runs the experts and combines the results.
        # Otherwise, the same plan processes the rows from all-gather.
        if side is not None and self._dp_verify_experts is not None:
            run_experts = self._dp_verify_experts
        elif plan is not None:
            run_experts = functools.partial(run_experts, decode_plan=plan)
        limit = _MOE_MAX_ROWS
        transport = context_plan if context_plan is not None else core.comm
        if context_chunks is not None:
            # Every EP rank enters the same number of rounds, including ranks with no rows left.
            assert transport is not None
            limit = transport.max_num_tokens_per_rank
            route_rows = limit * len(context_chunks)
            if expert_input is None:
                assert context_plan is None
                expert_input = mxfp8_quantize(x_route, False)
        if context_plan is not None:
            # Each launch runs its part of this rank's routed rows and of the shared expert's rows.
            parts, shared_parts = [], []
            spans = context_plan.spans(num_tokens, context_chunks)
            for (span, kept), exchange_rows in zip(spans, context_chunks, strict=True):
                part = expert_input
                if len(context_chunks) > 1:
                    # The native exchange reads its inputs from the plan's own slots.
                    data, scales = expert_input
                    blocks = d.hidden // 32
                    part = context_plan.inputs(span.stop - span.start)
                    part[0].copy_(data[span])
                    part[1].copy_(scales[span.start * blocks : span.stop * blocks])
                out, shared_out = ergo_shared_context_experts(
                    part,
                    ids[span],
                    weights[span],
                    expert.fc1_w,
                    expert.fc1_s,
                    expert.fc2_w,
                    expert.fc2_s,
                    expert.norm,
                    eps,
                    x[span],
                    L.shared_up.t(),
                    L.shared_down.t(),
                    exchange=context_plan,
                    exchange_rows=exchange_rows,
                )
                if kept:
                    parts.append(out)
                    shared_parts.append(shared_out)
            shared = shared_parts[0] if len(shared_parts) == 1 else torch.cat(shared_parts, 0)
        else:
            parts = []
            for start in range(0, route_rows, limit):
                launch = run_experts
                if context_chunks is not None:
                    launch = functools.partial(
                        run_experts,
                        exchange=transport,
                        exchange_rows=context_chunks[start // limit],
                    )
                stop = min(start + limit, route_rows)
                if expert_input is None:
                    chunk = x_route[start:stop]
                else:
                    data, scales = expert_input
                    blocks = d.hidden // 32
                    chunk = (data[start:stop], scales[start * blocks : stop * blocks])
                parts.append(
                    launch(
                        chunk,
                        ids[start:stop],
                        weights[start:stop],
                        expert.fc1_w,
                        expert.fc1_s,
                        expert.fc2_w,
                        expert.fc2_s,
                        ones,
                        expert.norm,
                        d.num_experts,
                        d.top_k,
                        d.inter,
                        offset,
                        local,
                        eps,
                        dtype,
                        append,
                        pdl,
                    )
                )
        if core.attention_dp:
            # The exchange returns complete sums. Gathered inputs still need reduce-scatter.
            routed = parts[0] if len(parts) == 1 else torch.cat(parts, 0)
            if not exchange:
                routed = core.dp_reduce_scatter(
                    routed, dp_sizes, core.dp_group, process_group=core.dp_process_group
                )
            if side is not None:
                torch.cuda.current_stream(x.device).wait_stream(side)
        else:
            # Every rank holds every token, its own experts and its own units of the shared
            # expert: the sum over ranks completes each token's routes and the shared
            # expert's output.
            partial = parts[0] if append is not None else torch.cat([*parts, shared], 0)
            total = self._tp_sum(partial)
            routed, shared = total[:num_tokens], total[num_tokens:]
        return ergo_feed_forward_join(
            routed,
            shared,
            L.shared_norm,
            h,
            L.post_ffn_norm,
            L.ffn_branch,
            L.ffn_residual,
            next_norm,
            eps,
            **({"prefill_sms": self._prefill_sms} if self._prefill_sms else {}),
            **({"enable_pdl": True} if self._tp16_prefill and pdl else {}),
        )


def breakable_prefill(feature: PrefillCudaGraph) -> bool:
    return feature.backend == PrefillCudaGraphBackend.BREAKABLE and not feature.attention_dp


class PlainPrefillTarget(LayerTarget):
    """Run native attention on all context rows and any generation suffix."""

    _decode = False


class PlainDecodeTarget(LayerTarget):
    """Run native attention without context rows."""

    _decode = True


@PrefillCudaGraph.supported(when=breakable_prefill)
class StagedTarget(LayerTarget):
    """Bind global pages once per step, outside any replayed prefill body."""

    def __init__(
        self,
        core: ErgoDecoder,
        layers: list[LayerWeights],
        tp_sum: Callable[[torch.Tensor], torch.Tensor],
        *,
        pages: "AggregateGlobalAttention | None" = None,
    ) -> None:
        super().__init__(core, layers, tp_sum, mixed_global=pages is not None)
        self._pages = pages
        if self.overlap and pages is not None and core.w["final_norm"].is_cuda:
            self._shared_stream = torch.cuda.Stream(device=core.w["final_norm"].device)

    overlap = False

    def _step_attention(self, md: TrtllmAttentionMetadata) -> tuple[Callable, Callable]:
        pages = self._pages
        if pages is None:
            return super()._step_attention(md)
        step = pages.prepare(md)

        def global_attention(
            *,
            q: torch.Tensor,
            output: torch.Tensor,
            local_layer_idx: int,
            predicted_tokens_per_seq: int,
            qk_norm: tuple[torch.Tensor, float] | None = None,
            **_,
        ) -> torch.Tensor:
            pages.attend(
                step, q, output, local_layer_idx, predicted_tokens_per_seq, qk_norm=qk_norm
            )
            return output

        return global_attention, thop_attention


class StagedDecodeTarget(StagedTarget):
    """Decode or verify without replaying prefill attention."""

    _decode = True


class StagedPrefillTarget(StagedTarget):
    """Bind live attention pages before replaying a breakable prefill."""

    _decode = False

    def __init__(
        self,
        core: ErgoDecoder,
        layers: list[LayerWeights],
        tp_sum: Callable,
        *,
        pages: AggregateGlobalAttention | None = None,
    ) -> None:
        super().__init__(core, layers, tp_sum, pages=pages)
        self._replay = None if core.attention_dp else PrefillAttentionReplay()

    def prepare(
        self, md: TrtllmAttentionMetadata, spec_metadata: DFlashSpecMetadata | None
    ) -> AbstractContextManager[None]:
        assert self._replay is not None
        return self._replay.step(md.num_tokens, self._bind_layer_attention(md, spec_metadata))

    def _body_attention(
        self, md: TrtllmAttentionMetadata, spec_metadata: DFlashSpecMetadata | None
    ) -> LayerAttention:
        if self._replay is not None and is_in_breakable_cuda_graph():
            return self._replay.layer
        return super()._body_attention(md, spec_metadata)


def _eager_decode(feature: PrefillCudaGraph) -> bool:
    return not feature.compiles_decode


@PrefillCudaGraph.supported(when=_eager_decode)
class PagedTarget(LayerTarget):
    """Keep sliding layers native; pass global ops only the current manager's typed E4M3 pages."""

    def __init__(
        self,
        core: ErgoDecoder,
        layers: list[LayerWeights],
        tp_sum: Callable[[torch.Tensor], torch.Tensor],
        *,
        bind_attention: Callable[[TrtllmAttentionMetadata], GlobalAttention],
    ) -> None:
        super().__init__(core, layers, tp_sum, mixed_global=True)
        self._bind_attention = bind_attention

    def _step_attention(self, md: TrtllmAttentionMetadata) -> tuple[Callable, Callable]:
        manager = md.kv_cache_manager
        if not isinstance(manager, ErgoKVCacheManager):
            raise ValueError("Global E4M3 attention requires the step's native V2 cache manager")
        attend = self._bind_attention(md)

        def global_attention(
            *,
            q: torch.Tensor,
            output: torch.Tensor,
            local_layer_idx: int,
            predicted_tokens_per_seq: int,
            kv_cache_block_offsets: torch.Tensor,
            qk_norm: tuple[torch.Tensor, float] | None = None,
            **_,
        ) -> torch.Tensor:
            binding = manager.get_e4m3_attention_pages(local_layer_idx)
            table = kv_cache_block_offsets[binding.table_index, : md.num_seqs]
            extra = {} if qk_norm is None else dict(qk_norm=qk_norm)
            return attend(q, output, binding.blocks, table, md, predicted_tokens_per_seq, **extra)

        return global_attention, thop_attention


class ErgoModel(SpecDecOneEngineForCausalLM[ErgoDecoder, PretrainedConfig]):
    step_targets = (PlainPrefillTarget, PlainDecodeTarget)
    # A request whose prefetched KV lands late waits for a free slot instead of pausing a running one.
    runtime_hooks = replace(DEFAULT_RUNTIME_HOOKS, landed_generation_last=True)

    @classmethod
    def get_model_defaults(cls, llm_args: TorchLlmArgs) -> dict:
        # The LM head writes its fp32 accumulator. Rounded to bf16, logits around 10 are 0.06
        # apart: distinct tokens tie exactly, and greedy decoding picks between them by index.
        # An explicit `lm_head_output_dtype` still wins.
        return {"lm_head_output_dtype": "float32"}

    @classmethod
    def _build_decoder(cls, model_config: ModelConfig) -> ErgoDecoder:
        return ErgoDecoder(model_config, step_targets=cls.step_targets)

    def __init__(self, model_config: ModelConfig) -> None:
        cfg = model_config.pretrained_config
        if cfg is None:
            raise ValueError("Ergo needs a checkpoint configuration")
        # DecoderModelForCausalLM's constructor, not SpecDecOneEngineForCausalLM's: that one
        # builds the drafter from its checkpoint's config as it is, and Ergo's needs one
        # field set first (`_build_dspark`). The attributes below are the ones it would have set;
        # the forward, the weight loading and the worker hooks stay the base's.
        DecoderModelForCausalLM.__init__(
            self,
            self._build_decoder(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        self.spec_config = getattr(model_config, "spec_config", None)
        self.draft_config = None
        self.draft_model = None
        self.spec_worker = None
        self.use_separate_draft_kv_cache = False
        self.spec_decode_fast_paths = False
        # The capture slot of the final hidden states in the spec metadata.
        self.layer_idx = -1
        if self.spec_config is not None:
            self._build_dspark(model_config, self.spec_config)

    def _build_dspark(self, model_config: ModelConfig, spec_config: DSparkDecodingConfig) -> None:
        """The drafter's config (its checkpoint under the target's execution layout and KV
        dtype), the engine's DSpark drafter and worker, appended to the epilogue in that
        order: the steps `SpecDecOneEngineForCausalLM` takes for a standalone drafter, with
        the drafter's causality stated in its config."""
        from tensorrt_llm._torch.speculative import (
            get_spec_worker,
            should_use_separate_draft_kv_cache,
        )

        from .speculative.worker import ErgoDSparkWorker

        assert spec_config.spec_dec_mode.is_dspark(), (
            f"speculative decoding {type(spec_config).__name__}; standalone DSpark only"
        )
        assert not spec_config.draft_is_embedded_in_target, (
            "the DSpark drafter is a checkpoint of its own (speculative_model)"
        )
        draft_config = ModelConfig.from_pretrained(
            spec_config.speculative_model,
            **external_drafter_config_kwargs(model_config, spec_config),
        )
        draft_config.extra_attrs = model_config.extra_attrs
        if model_config.quant_config.kv_cache_quant_algo == QuantAlgo.FP8:
            draft_config.quant_config.kv_cache_quant_algo = QuantAlgo.FP8
        elif (
            getattr(draft_config, "torch_dtype", torch.bfloat16) != torch.bfloat16
            or getattr(draft_config.quant_config, "quant_algo", None) is not None
            or draft_config.quant_config.kv_cache_quant_algo is not None
        ):
            raise ValueError("Ergo DSpark requires BF16 draft weights and BF16 draft KV")
        self.draft_config = draft_config
        self.use_separate_draft_kv_cache = should_use_separate_draft_kv_cache(spec_config)
        # The drafter checkpoint (`Amazon-FMR/Ergo-dspark`) declares neither `is_causal` nor
        # `sliding_window_non_causal`, and every layer of it is a sliding-window layer. It
        # was trained causal inside the draft block: a draft position attends to the context
        # and to the block positions before it. The engine's drafter reads an undeclared
        # config as non-causal, so the config is completed here. On six prompts (246 tokens,
        # eight draft tokens a step, attention TP 4) a verify step accepts 3.84 to 4.39
        # tokens causal over repeated runs, 3.90 in most of them, and 2.32 non-causal.
        drafter = draft_config.pretrained_config
        if (
            getattr(drafter, "is_causal", None) is None
            and getattr(drafter, "sliding_window_non_causal", None) is None
        ):
            drafter.is_causal = True
        # The engine's builder for the mode: its GQA DSpark drafter for this checkpoint.
        draft_model = get_draft_model(model_config, draft_config, self.lm_head, self.model)
        draft_model.logits_processor = self.logits_processor
        # The drafter's embedding and LM head are this model's. Shared here, not only when
        # the drafter's weights load: the head the engine checks against
        # `lm_head_output_dtype` is then the one that runs, and the drafter's own
        # placeholders are never materialized.
        draft_model.load_weights_from_target_model(self)
        self.draft_model = draft_model
        self.epilogue.append(draft_model)

        self.spec_worker = get_spec_worker(
            spec_config,
            model_config,
            model_config.mapping.mapping_for_full_rows(),
            use_separate_draft_kv_cache=self.use_separate_draft_kv_cache,
            key_exchange=None,
            spec_decode_fast_paths=False,
            standalone_dspark_worker_cls=ErgoDSparkWorker,
        )
        self._enable_vocab_parallel_argmax(model_config, None)
        self.spec_worker.set_draft_model(draft_model)
        self.spec_worker.set_target_model(self)
        self.epilogue.append(self.spec_worker)

    def forward(
        self,
        attn_metadata: TrtllmAttentionMetadata,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        return_context_logits: bool = False,
        spec_metadata: DFlashSpecMetadata | None = None,
        resource_manager: ResourceManager | None = None,
        **kwargs,
    ) -> torch.Tensor:
        with self.model.prefill_step(attn_metadata, spec_metadata):
            return super().forward(
                attn_metadata,
                input_ids=input_ids,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                return_context_logits=return_context_logits,
                spec_metadata=spec_metadata,
                resource_manager=resource_manager,
                **kwargs,
            )

    def load_weights(
        self, weights: dict[str, torch.Tensor], *args: object, **kwargs: object
    ) -> None:
        _weights.MODEL_WEIGHTS.load(self, weights)

    def _can_bind_ancestral_sampler(self) -> bool:
        """Check this rank's DSpark sampling policy and draft head before the group vote."""
        spec = self.spec_config
        return (
            self.spec_worker is not None
            and self.draft_model is not None
            and spec is not None
            and spec.use_rejection_sampling
            and spec.rejection_sample_method == "block"
            and spec.advanced_sampling_mode is AdvancedSamplingMode.FULL
            and self.spec_worker.can_bind_ancestral_sampler(self.draft_model)
        )

    def post_load_weights(self) -> None:
        super().post_load_weights()
        self.model.prepare_targets()


class StagedDecoder(ErgoDecoder):
    """Both step targets share the same global page views and staging allocation."""

    def __init__(
        self,
        model_config: ModelConfig,
        *,
        step_targets: tuple[type[LayerTarget], type[LayerTarget]],
        mixed_global: bool,
        share_heads: bool = False,
        generation_only: bool = False,
        shared_group: list[int] | None = None,
        decode_replicas: int = 0,
    ) -> None:
        self._shared_group = shared_group
        self._decode_replicas = decode_replicas
        self._mixed_global = mixed_global
        super().__init__(model_config, step_targets=step_targets)
        self._share_heads = share_heads
        self._generation_only = generation_only
        if mixed_global:
            self._declare_global_storage()

    def _build_targets(self, tp_sum: Callable) -> tuple[LayerTarget, LayerTarget]:
        pages = None
        if self._mixed_global:
            # Head sharing starts with a collective. Check local limits before it.
            with _TargetSetup(self) if self._share_heads else nullcontext():
                from .paged_attention import PagedGlobalAttention

                device = self.w["final_norm"].device
                global_layers = [i for i, local in enumerate(self.is_local) if not local]
                limits = PagedGlobalAttention.staging_limits(
                    self.model_config,
                    device,
                    self.dims.heads_kv,
                    generation_only=self._generation_only,
                )
            pages = PagedGlobalAttention(
                self.model_config.mapping,
                limits,
                global_layers,
                device,
                self.dims.heads_kv,
                share_heads=self._share_heads,
                generation_only=self._generation_only,
            )
        prefill, decode = self._targets
        if not issubclass(prefill, StagedTarget) or not issubclass(decode, StagedTarget):
            raise TypeError("Staged attention needs a staged prefill and decode target")
        layers = _layer_views(self.w, self.dims, self.is_local)
        return prefill(self, layers, tp_sum, pages=pages), decode(self, layers, tp_sum, pages=pages)


class BreakableModel(ErgoModel):
    step_targets = (StagedPrefillTarget, StagedDecodeTarget)
    supports_prefill_cuda_graph = True
    mixed_global = False

    @classmethod
    def _build_decoder(cls, model_config: ModelConfig) -> StagedDecoder:
        return StagedDecoder(
            model_config, step_targets=cls.step_targets, mixed_global=cls.mixed_global
        )


class MixedGlobalModel(BreakableModel):
    runtime_hooks = replace(ErgoModel.runtime_hooks, kv_cache_manager_cls=ErgoKVCacheManager)
    mixed_global = True


class PagedModel(ErgoModel):
    """A disaggregated worker with a common target and draft KV allocator."""

    runtime_hooks = replace(ErgoModel.runtime_hooks, kv_cache_manager_cls=ErgoKVCacheManager)

    def __init__(self, model_config: ModelConfig) -> None:
        from .kernels.paged_verify_launch import PAGE

        super().__init__(model_config)
        if self.draft_model is None or self.draft_model.block_size != QUERY_ROWS - 1:
            raise ValueError("Paged attention needs the trained DSpark block width")
        if not self.draft_model.reads_managed_ctx_pages(PAGE):
            raise ValueError(
                "Paged attention requires the loaded drafter to read managed context pages"
            )

        if self.spec_worker is not None:
            self.spec_worker.enable_paged_verification()
            mapping = model_config.mapping
            if (mapping.tp_size == 8 and not mapping.enable_attention_dp) or (
                mapping.tp_size in (16, 32) and mapping.enable_attention_dp
            ):
                self.spec_worker.enable_ergo_kv(self.draft_model)

    @staticmethod
    def requires_kv_cache_manager_v2(pretrained_config: PretrainedConfig | None = None) -> bool:
        return True


class PagedTPModel(PagedModel):
    decoder_cls = ErgoDecoder

    @classmethod
    def _build_decoder(cls, model_config: ModelConfig) -> ErgoDecoder:
        from .kernels.paged_verify_launch import HEAD_DIM, HEADS, MAX_UNITS, PAGE
        from .ops.attention.mixed_global_attention import prepare_worker_paths

        cfg, mapping = model_config.pretrained_config, model_config.mapping
        tp = mapping.attn_tp_size
        if (
            cfg is None
            or mapping.enable_attention_dp
            or tp not in (4, 8)
            or mapping.tp_size != tp
            or cfg.num_key_value_heads != 8
            or cfg.num_attention_heads != 8 * HEADS
            or cfg.head_dim != HEAD_DIM
            or model_config.torch_dtype != torch.bfloat16
            or model_config.quant_config.kv_cache_quant_algo is not None
        ):
            raise ValueError(
                "Paged Ergo attention requires BF16 target KV defaults and TP4 or TP8 GQA"
            )
        kv_heads = cfg.num_key_value_heads // tp
        max_seq, max_batch = model_config.max_seq_len, model_config.max_batch_size
        if (
            max_seq is None
            or not 0 < max_seq <= cfg.max_position_embeddings
            or max_batch is None
            or not 0 < max_batch * kv_heads <= MAX_UNITS
        ):
            raise ValueError(
                "Paged Ergo attention requires bounded sequence and worker batch capacities"
            )

        def prepare(core: ErgoDecoder) -> GlobalAttentionPaths:
            return prepare_worker_paths(
                core.w["final_norm"].device,
                kv_heads=kv_heads,
                scratch_pages=(max_seq + PAGE - 1) // PAGE,
                enable_pdl=get_env_enable_pdl(),
                max_batch=max_batch,
            )

        return cls.decoder_cls(
            model_config, step_targets=cls.step_targets, prepare_global_attention=prepare
        )
