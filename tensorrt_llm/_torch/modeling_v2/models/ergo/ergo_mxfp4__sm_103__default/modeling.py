# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelCore: Ergo / MXFP4 routed experts / sm_103 / default.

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

The collectives are plain sums over the TP group: `comm/allreduce` with no fusion inside one
node, the family's `ergo_mnnvl_sum` when the group spans nodes. The post-norms read the
completed sum, so the residual-add + norm fusion the other families use does not apply.

Each chain of elementwise and reduction steps above is one kernel of the family's `ops/`. A
residual join also writes the pre-norm the next sublayer reads (`ergo_gated_residual`, and
`ergo_feed_forward_join` for a MoE layer, which adds the normalized shared expert first), so
a layer makes two passes over the stream. The q and k norms run in place on the projection's
output (`ergo_qk_norm`), the activation in place on its input (`ergo_relu2`), the router is
one kernel from the logits (`ergo_router`), and the experts' entry normalizes and sums a
token's routes into the collective's message (`ergo_mxfp4_experts`). For CUDA graphs with
at most 16 rows, `ergo_mm` uses a small-batch GEMM. TP16 decode uses a CTA cluster for
nine router rows. Other router projections use dot products for up to 15 rows and cuBLAS
for larger inputs.

Under attention DP each rank owns its requests, including all their KV heads. The dense
block and the shared expert run on that rank. An eight-rank context worker can distribute
global attention by KV head when the histories are uneven. The owner collects the heads
before the output projection. For routed experts, `comm/allgather` gathers all tokens.
Each rank runs its experts. `comm/reducescatter` returns the sum to each token's owner.

Speculative decoding is the engine's standalone DSpark: a drafter checkpoint of its own and
the engine's worker, which verifies, accepts and drafts after this forward (the shell is a
`SpecDecOneEngineForCausalLM` that completes the drafter's config before the engine builds it).
The ModelCore's part is three things. A generation request arrives as `max_draft_len + 1`
rows, which the attention op is told. The residual stream after each layer the drafter
conditions on goes to the worker's capture buffer, which holds it in bf16. And the drafter
embeds its anchor and mask tokens with this model's embedding, `embed_tokens`.

Weights are ModelCore-owned and declared in the sibling weights.py.
"""

import functools
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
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
from tensorrt_llm._torch.models.modeling_speculative import (
    SpecDecOneEngineForCausalLM,
    external_drafter_config_kwargs,
    get_draft_model,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.runtime_hooks import DEFAULT_RUNTIME_HOOKS
from tensorrt_llm._utils import get_hf_rope_theta, mpi_disabled
from tensorrt_llm.functional import AllReduceFusionOp
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode, PrefillCudaGraphBackend
from tensorrt_llm.quantization.mode import QuantAlgo

from ..cache_layout import GlobalAttention, GlobalAttentionPaths, global_e4m3_layer_specs
from ..kernels.paged_verify_launch import QUERY_ROWS
from ..ops.activation.ergo_relu2 import ergo_relu2
from ..ops.attention.ergo_qk_norm import ergo_qk_norm
from ..ops.attention.ergo_qkv import QkvProjectionPlan, ergo_qkv
from ..ops.attention.ergo_sliding_attention import SlidingAttention
from ..ops.comm.ergo_collective_join import (
    ExpertShard,
    ergo_collective_experts,
    ergo_collective_join,
)
from ..ops.comm.ergo_mnnvl_sum import ergo_mnnvl_sum
from ..ops.gemm.ergo_decode_projection import DecodeProjectionPlan, ergo_decode_projection
from ..ops.gemm.ergo_mm import SMALL_ROWS, ergo_mm
from ..ops.moe.ergo_mxfp4_experts import ergo_mxfp4_experts
from ..ops.moe.ergo_replica_slots import MAX_REPLICA_ROWS, ergo_replica_router
from ..ops.moe.ergo_router import (
    DOT_ROWS,
    ergo_prefill_router,
    ergo_router,
    ergo_router_logits,
    ergo_verify_logits,
)
from ..ops.residual.ergo_gated_residual import (
    PERSISTENT_JOIN_MIN_ROWS,
    ergo_feed_forward_join,
    ergo_gated_residual,
    ergo_gated_residual_for_experts,
    ergo_prenorm,
    gate_coefficients,
)
from . import weights as _weights
from .prefill_attention import LayerAttention, PrefillAttentionReplay
from .window_manager import ErgoContextWindowPlan, ErgoContextWindows

if TYPE_CHECKING:
    from .paged_attention import GlobalAttention as AggregateGlobalAttention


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

# The routed experts run over at most this many rows a call: one prefill chunk at a
# `max_num_tokens` of 16384. Every token is independent through routing, quantization and the
# expert GEMMs, so the calls re-joined are the whole step. The bound caps the kernel's per-route
# output rows (about top_k / ep_size rows of width H per token). It is not smaller because the
# expert GEMM pads each expert's rows to a 128-row tile: at 2048 rows an EP4 rank's 64 experts
# get about 64 rows each and half of every tile is padding, at 16384 they get 512. Measured on a
# GB300 rank, a 16384-row step in one call instead of eight needs 3.9 GiB more and its forward
# is 1.4 times faster.
_MOE_MAX_ROWS = 16384
_PREFILL_PDL_MAX_ROWS = 512

# Paged decode graphs overlap the shared expert for these local verification batches.
_TEP8_VERIFY_ROWS = range(QUERY_ROWS, 10 * QUERY_ROWS + 1, QUERY_ROWS)
_DEP16_VERIFY_ROWS = range(QUERY_ROWS, 12 * QUERY_ROWS + 1, QUERY_ROWS)

# A decode step is one row a request, or under speculative decoding the anchor and the draft
# tokens of one request. The largest step each entry's kernel for such a step is certified
# at is the entry's own constant: `SMALL_ROWS` of `ergo_mm`, `DOT_ROWS` of
# `ergo_router_logits`.
_SMALL_GEMM_ROWS = SMALL_ROWS
_ROUTER_DOT_ROWS = DOT_ROWS


class _LayerWeights(NamedTuple):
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


def _layer_views(w, d, is_local: list[bool]) -> list[_LayerWeights]:
    layers = []
    for i in range(d.num_layers):
        dense = i < d.num_dense
        attn_branch, attn_residual = gate_coefficients(w[f"l{i}_post_attn_scale"])
        ffn_branch, ffn_residual = gate_coefficients(w[f"l{i}_post_ffn_scale"])

        def moe(name: str, i=i, dense=dense):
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
            if slots is not None and d.replica_offset is not None
            else slots
        )
        layers.append(
            _LayerWeights(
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


def _tp_sum(core: "ErgoMxfp4DefaultModelingV2") -> Callable[[torch.Tensor], torch.Tensor]:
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
            hidden=core.model_config.pretrained_config.hidden_size,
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


class ErgoMxfp4DefaultModelingV2(DecoderModel):
    def __init__(
        self,
        model_config: ModelConfig,
        *,
        prepare_global_attention: Callable[["ErgoMxfp4DefaultModelingV2"], GlobalAttentionPaths]
        | None = None,
    ) -> None:
        super().__init__(model_config)
        cfg = model_config.pretrained_config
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
        self._prepare_global_attention = prepare_global_attention
        if prepare_global_attention is not None:
            self._declare_global_storage()

        self.dims = _weights.MODEL_WEIGHTS.dims(self)
        self.w = _weights.MODEL_WEIGHTS.declare(self.dims)
        if model_config.moe_load_balancer is not None:
            from tensorrt_llm._torch.modeling_v2.catalog.moe.eplb import EplbLayer, eplb_slots

            for i in range(self.dims.num_dense, self.dims.num_layers):
                EplbLayer.register(
                    eplb_slots(model_config, i, self.dims.num_experts), self.dims.top_k
                )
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

        self._prefill: "_Target | None" = None
        self._decode: "_Target | None" = None

    def _declare_global_storage(self) -> None:
        cfg = self.model_config.pretrained_config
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

    def post_load_weights(self) -> None:
        """Construct the two Targets, now that the weights are real.

        Must only be called after meta init is over, never from `__init__`, where the shell's
        containers are still meta.

        Named for the shell hook that drives it. Not an override: that hook lives on
        DecoderModelForCausalLM, and a core derives from DecoderModel, which has no such
        method -- so there is no super() to call here.
        """
        tp_sum = _tp_sum(self)
        layers = _layer_views(self.w, self.dims, self.is_local)
        if self._prepare_global_attention is None:
            self._prefill = _Target(self, layers, tp_sum, decode=False)
            self._decode = _Target(self, layers, tp_sum, decode=True)
        else:
            paths = self._prepare_global_attention(self)
            if not self.attention_dp and self.dims.attn_tp == 4:
                self._prefill = _PagedPrefillTarget(self, layers, tp_sum, paths.bind_prefill)
            else:
                self._prefill = _PagedGlobalTarget(
                    self, layers, tp_sum, decode=False, bind_attention=paths.bind_prefill
                )
            self._decode = _PagedGlobalTarget(
                self,
                layers,
                tp_sum,
                decode=True,
                bind_attention=paths.bind_generation,
            )

    def _select_target(self, attn_metadata) -> "_Target":
        """Which Target runs this step.

        One host-side integer read and nothing else: a decode-only CUDA graph is a per-capture
        constant environment. A mixed batch -- context and generation rows in one step -- goes
        to prefill, so prefill is the general case and decode the specialization that may
        assume it has no context rows.
        """
        return self._decode if attn_metadata.num_contexts == 0 else self._prefill

    def prefill_step(
        self, md: TrtllmAttentionMetadata, spec_metadata, *, drafter
    ) -> AbstractContextManager[None]:
        target = self._prefill if md.num_contexts else None
        manager = md.kv_cache_manager
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        policy = manager.context_cache_policy if isinstance(manager, KVCacheManagerV2) else None
        if policy is not None:
            if not isinstance(policy, ErgoContextWindows):
                raise ValueError("Unexpected context cache policy for the selected model")
            if (
                isinstance(target, _PagedPrefillTarget)
                and drafter is not None
                and spec_metadata is not None
            ):
                return target.prepare(
                    md, spec_metadata, self._protected_rows(md, spec_metadata, drafter, policy)
                )
            policy.require_unprotected_rows(md)
        if isinstance(target, _PagedPrefillTarget):
            return target.prepare(md, spec_metadata, nullcontext((0,) * md.num_contexts))
        if isinstance(target, _StagedTarget) and is_in_breakable_cuda_graph():
            return target.prepare(md, spec_metadata)
        return nullcontext()

    @contextmanager
    def _protected_rows(
        self, md, spec_metadata, drafter, policy: ErgoContextWindows
    ) -> Iterator[tuple[int, ...]]:
        with policy.borrow_context_rows(md) as floors:
            if any(floors):
                spec = self.model_config.spec_config
                policy.check_capture_layout(
                    self.window,
                    self.is_local,
                    drafter.target_layer_ids,
                    spec.target_layer_ids if spec is not None else None,
                    spec_metadata.layers_to_capture,
                )
            yield floors

    def _dp_sizes(self, md, num_tokens: int) -> list[int] | None:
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
        attn_metadata: AttentionMetadata,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """Route the step, and nothing else."""
        return self._select_target(attn_metadata).forward(attn_metadata, *args, **kwargs)


def _rows_per_generation(md, spec_metadata) -> int:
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


@MoeLoadBalancer.supported(
    when=lambda feature: feature.mode == "static" and feature.moe_ep_size in (8, 16)
)
class _Target:
    """One execution path of the ModelCore: prefill (the general case: context rows, and
    possibly generation rows beside them) or decode (no context rows). The decode Target passes
    the attention op zero context rows as a constant; the prefill Target reads the counts from
    the step's metadata. A step with no context rows gets the same values from either."""

    def __init__(
        self,
        core: ErgoMxfp4DefaultModelingV2,
        layers: list[_LayerWeights],
        tp_sum: Callable[[torch.Tensor], torch.Tensor],
        *,
        decode: bool,
        mixed_global: bool = False,
    ) -> None:
        self.core = core
        self._decode = decode
        # Off unless TRTLLM_MODELING_V2_VALIDATE asks for it; read once here rather than per
        # forward.
        self._contract_pending = step_contract_enabled()
        # `TRTLLM_ENABLE_PDL`, the engine's switch for programmatic dependent launch, read once
        # here: a step reads no environment variable.
        self._enable_pdl = get_env_enable_pdl()
        cfg = core.model_config.pretrained_config
        d = core.dims
        w = core.w
        device = w["final_norm"].device
        mapping = core.model_config.mapping
        self._fuse_local_rope = (
            not core.attention_dp
            and (mapping.world_size, d.heads_q) in ((8, 8), (16, 4))
            and mapping.gpus_per_node == 4
            and (d.heads_kv, cfg.head_dim, core.theta) == (1, 128, 1_000_000.0)
            and d.dtype == torch.bfloat16
        )
        self._decode_expert_plan = None
        self._replica_plan = None
        self._router_plan = None
        self._router_logits: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor] = (
            ergo_router_logits
        )
        self._shared_stream = None
        self._router_stream = None
        self._projections: DecodeProjectionPlan | None = None
        self._collective = None
        self._collective_rows = 0
        self._expert_rank = mapping.moe_ep_rank
        self._expert_ranks = mapping.moe_ep_size
        if (
            decode
            and not core.attention_dp
            and (mapping.world_size, d.local_experts) in ((8, 32), (16, 16))
            and mapping.gpus_per_node == 4
            and device.type == "cuda"
            and (d.hidden, d.inter, d.top_k) == (8192, 4096, 8)
        ):
            from ..kernels.routed_experts import DecodeExpertPlan

            self._decode_expert_plan = DecodeExpertPlan.build(device, d.local_experts)
            if mapping.tp_size == 16 and d.num_experts == 256 and d.dtype == torch.bfloat16:
                from ..kernels.router_projection import RouterProjectionPlan

                self._router_logits = functools.partial(
                    ergo_verify_logits, RouterProjectionPlan(device, self._enable_pdl)
                )
                self._shared_stream = torch.cuda.Stream(device=device)
            if d.replica_offset is not None:
                from ..kernels.replica_router import ReplicaRouterPlan

                self._replica_plan = DecodeExpertPlan.build(device, d.local_slots)
                self._router_plan = ReplicaRouterPlan.build(
                    device, self._expert_ranks, self._enable_pdl
                )
            if mapping.tp_size == mapping.moe_ep_size and d.dtype == torch.bfloat16:
                from ..kernels.collective_residual_plan import CollectiveResidualPlan

                offset = 0 if self._replica_plan is not None else d.expert_offset
                self._collective = CollectiveResidualPlan.build(
                    mapping, cfg.rms_norm_eps, offset, d.local_slots, enable_pdl=self._enable_pdl
                )
                self._collective_rows = self._collective.max_tokens
                if self._replica_plan is not None:
                    self._collective_rows = min(self._collective_rows, MAX_REPLICA_ROWS)
        self._tp16_prefill = (
            mixed_global
            and not decode
            and not core.attention_dp
            and device.type == "cuda"
            and mapping.tp_size == mapping.world_size == 16
            and mapping.gpus_per_node == 4
            and core.model_config.max_batch_size == 1
            and d.dtype == torch.bfloat16
            and (d.hidden, d.inter, d.top_k, d.local_experts, d.num_experts)
            == (8192, 4096, 8, 16, 256)
        )
        if self._tp16_prefill:
            from ..kernels.routed_experts import DecodeExpertPlan

            self._decode_expert_plan = DecodeExpertPlan.build(device, d.local_experts, prefill=True)
        self._prefill_sms = (
            torch.cuda.get_device_properties(device).multi_processor_count
            if not decode
            and not core.attention_dp
            and (mapping.world_size == 8 or self._tp16_prefill)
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
        self._tp_sum = tp_sum
        # fused_qk_norm_rope requires valid q/k norm weight tensors even when is_qk_norm=False,
        # where the values are unused.
        self._no_qk_norm = torch.zeros(cfg.head_dim, dtype=d.dtype, device=device)
        # The MoE kernel's three output-scale operands; MXFP4 weights with MXFP8 activations
        # leave them at 1.
        ones = torch.ones(d.local_slots, dtype=torch.float32, device=device)
        self._scale_ones = ones[: d.local_experts] if d.replica_offset is not None else ones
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

    def _check_step_contract(self, md) -> None:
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
        spec_metadata,
        attention: tuple[Callable, Callable] | None = None,
    ) -> LayerAttention:
        self._check_step_contract(md)
        step = self.step_args(md)
        if attention is None:
            attention = self._step_attention(md)
        width = _rows_per_generation(md, spec_metadata)
        core = self.core
        full_window = md.max_seq_len
        head_dim = core.model_config.pretrained_config.head_dim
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
        if self._tp16_prefill and md.num_contexts == 1 and attention[1] is thop_attention:
            local_step = thop_attention.bind_context(attention_window_size=core.window, **fixed)

        def attend(qkv: torch.Tensor, out: torch.Tensor, layer: int) -> torch.Tensor:
            local = self._layers[layer].is_local
            if local and local_step is not None:
                return local_step(qkv, out, layer)
            return attention[local](
                q=qkv,
                output=out,
                local_layer_idx=layer,
                attention_window_size=core.window if local else full_window,
                **fixed,
            )

        return attend

    def _body_attention(self, md: TrtllmAttentionMetadata, spec_metadata) -> LayerAttention:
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
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        lora_params: dict | None = None,
        spec_metadata=None,
        **kwargs,
    ) -> torch.Tensor:
        """The decoder stack on an fp32 residual stream `h`.

        A residual join and the pre-norm after it are one kernel, so the stream `h` and the
        next sublayer's input `x` come out of each join together.
        """
        core = self.core
        cfg = core.model_config.pretrained_config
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
        collective = self._collective if 0 < num_tokens <= self._collective_rows else None
        attn_out = torch.empty([num_tokens, d.q_width], dtype=dtype, device=h.device)
        dp_sizes = core._dp_sizes(attn_metadata, num_tokens)
        # A step the engine runs for a CUDA graph: the warm-up forwards and the capture.
        captured = attn_metadata.is_cuda_graph
        pdl = self._enable_pdl and (not self._tp16_prefill or num_tokens <= _PREFILL_PDL_MAX_ROWS)
        join_options = {"enable_pdl": True} if self._tp16_prefill and pdl else {}
        projections = self._projections if captured and num_tokens == QUERY_ROWS else None
        x = ergo_prenorm(h, self._layers[0].norm1, eps, dtype, **join_options)
        projected = self._projected_attention(attn_metadata, x, pos)
        attention = projected or self._body_attention(attn_metadata, spec_metadata)
        for i, L in enumerate(self._layers):
            # --- attention
            if projected is not None:
                attn_out = projected(x, attn_out, i)
            else:
                qkv = ergo_qk_norm(
                    ergo_mm(x, L.qkv, _SMALL_GEMM_ROWS, captured, pdl),
                    self._qk_weight[i],
                    eps,
                    d.heads_q,
                    d.heads_kv,
                    head_dim,
                    position_ids=pos if L.is_local and self._fuse_local_rope else None,
                    base=core.theta,
                )
                if L.is_local and not self._fuse_local_rope:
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
                attn_out = attention(qkv, attn_out, i)
            partial = self._project(attn_out, L.o, "o", captured, pdl)
            if projections is not None and L.router is not None:
                projections.prefetch(num_tokens, L.shared_up, L.router, L.shared_down)
            expert_input = None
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
                    h, x, data, scales = ergo_collective_join(*operands, quant=True)
                    expert_input = (data, scales)
            else:
                o = self._tp_sum(partial)
                if (
                    L.router is not None
                    and self._quantized_join_min_rows is not None
                    and num_tokens >= self._quantized_join_min_rows
                ):
                    h, x, data, scales = ergo_gated_residual_for_experts(
                        o,
                        h,
                        L.post_attn_norm,
                        L.attn_branch,
                        L.attn_residual,
                        L.norm2,
                        eps,
                        self._prefill_sms,
                        **join_options,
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
                        **join_options,
                    )
            # --- feed-forward
            next_norm = self._next_norm[i]
            if L.dense_up is not None:
                up = self._activate(ergo_mm(x, L.dense_up, _SMALL_GEMM_ROWS, captured, pdl), pdl)
                f = ergo_mm(up, L.dense_down, _SMALL_GEMM_ROWS, captured, pdl)
                if collective is not None:
                    h, x = ergo_collective_join(
                        collective, f, h, L.post_ffn_norm, L.ffn_branch, L.ffn_residual, next_norm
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
            else:
                prefetch = None
                if projections is not None and i + 1 < len(self._layers):
                    nxt = self._layers[i + 1]
                    prefetch = functools.partial(projections.prefetch, num_tokens, nxt.qkv, nxt.o)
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
                )
            # The drafter conditions on the residual stream after this layer, before any norm.
            if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                spec_metadata.maybe_capture_hidden_states(i, h)

        if projections is not None:
            projections.finish()
        # The last join's pre-norm is the final norm.
        return x

    def _moe_feed_forward(
        self,
        L: _LayerWeights,
        x: torch.Tensor,
        h: torch.Tensor,
        next_norm: torch.Tensor,
        num_tokens: int,
        dp_sizes: list[int] | None,
        captured: bool,
        expert_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        collective=None,
        prefetch: Callable[[], None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A MoE layer's feed-forward sublayer for its input `x` `[T, H]` and the stream `h`:
        the next stream and the next sublayer's input. `dp_sizes` is `_dp_sizes` of the step.
        `captured` is whether the step runs for a CUDA graph."""
        core = self.core
        cfg = core.model_config.pretrained_config
        d = core.dims
        eps = cfg.rms_norm_eps
        dtype = d.dtype

        pdl = self._enable_pdl and (not self._tp16_prefill or num_tokens <= _PREFILL_PDL_MAX_ROWS)
        # Both branches read the normalized rows. Under attention DP the shared
        # expert runs on local rows while the main stream gathers the routed rows.
        side = self._shared_stream
        if core.attention_dp:
            if self._decode:
                if not captured or dp_sizes is not None or num_tokens not in _DEP16_VERIFY_ROWS:
                    side = None
            elif side is not None:
                # The host counts give every rank the same size before the gather.
                rows = sum(dp_sizes) if dp_sizes is not None else num_tokens * self._expert_ranks
                if captured or not num_tokens or rows < _MOE_MAX_ROWS:
                    side = None
        elif self._expert_ranks == 8:
            if not captured or num_tokens not in _TEP8_VERIFY_ROWS:
                side = None
        elif collective is None or num_tokens != 9:
            side = None
        # Fork both projections from the same normalized rows. The experts only
        # need the router's result. The shared branch joins at the residual.
        router_stream = self._router_stream if captured and side is not None else None
        if side is not None:
            main = torch.cuda.current_stream(x.device)
            if router_stream is not None:
                router_stream.wait_stream(main)
            side.wait_stream(main)
        fused_prefill = self._tp16_prefill and num_tokens > 0
        with torch.cuda.stream(side) if side is not None else nullcontext():
            up = self._project(x, L.shared_up, "shared_up", captured, pdl)
            if fused_prefill:
                ids, weights, up = ergo_prefill_router(
                    x, L.router, L.router_bias, cfg.moe_routed_scaling_factor, up, enable_pdl=pdl
                )
            else:
                up = self._activate(up, pdl)
            shared = self._project(up, L.shared_down, "shared_down", captured, pdl)
        # The rows the routed experts run over: this rank's, or under attention DP every
        # rank's, gathered so that the routing is the same on every rank.
        if core.attention_dp:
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
        if not fused_prefill:
            with torch.cuda.stream(router_stream) if router_stream is not None else nullcontext():
                logits = self._router_logits(x_route, L.router, _ROUTER_DOT_ROWS)
                if self._replica_plan is not None and 0 < route_rows <= MAX_REPLICA_ROWS:
                    ids, weights = ergo_replica_router(
                        logits,
                        L.router_bias,
                        cfg.moe_routed_scaling_factor,
                        self._expert_rank,
                        self._router_plan,
                    )
                    expert, plan, ones = L.slots, self._replica_plan, self._slot_ones
                    offset, local = 0, d.local_slots
                else:
                    ids, weights = ergo_router(
                        logits, L.router_bias, d.top_k, cfg.moe_routed_scaling_factor
                    )
            if router_stream is not None:
                # The next use of this private stream waits on the main stream,
                # including the consumers of these temporary routing tensors.
                main.wait_stream(router_stream)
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
            )
        # Only the TP append consumes the shared rows inside the expert op.
        run_experts = (
            functools.partial(ergo_mxfp4_experts, append_stream=side)
            if side is not None and append is not None
            else ergo_mxfp4_experts
        )
        if plan is not None:
            run_experts = functools.partial(run_experts, decode_plan=plan)
        parts = []
        for start in range(0, route_rows, _MOE_MAX_ROWS):
            stop = min(start + _MOE_MAX_ROWS, route_rows)
            if expert_input is None:
                chunk = x_route[start:stop]
            else:
                data, scales = expert_input
                blocks = d.hidden // 32
                chunk = (data[start:stop], scales[start * blocks : stop * blocks])
            parts.append(
                run_experts(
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
            # The attention, the dense block and the shared expert are complete on the rank
            # that holds the token. Each route falls in one rank's expert window: the
            # reduce-scatter sums each contribution once and hands every rank its own rows.
            routed = parts[0] if len(parts) == 1 else torch.cat(parts, 0)
            routed = reducescatter(routed, dp_sizes, core.dp_group, core.dp_process_group)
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


def _breakable_prefill(feature: PrefillCudaGraph) -> bool:
    return feature.backend == PrefillCudaGraphBackend.BREAKABLE and not feature.attention_dp


@PrefillCudaGraph.supported(when=_breakable_prefill)
class _StagedTarget(_Target):
    """Bind global pages once per step, outside any replayed prefill body."""

    def __init__(
        self,
        core: ErgoMxfp4DefaultModelingV2,
        layers: list[_LayerWeights],
        tp_sum: Callable[[torch.Tensor], torch.Tensor],
        *,
        decode: bool,
        pages: "AggregateGlobalAttention | None",
    ) -> None:
        super().__init__(core, layers, tp_sum, decode=decode, mixed_global=pages is not None)
        self._pages = pages
        self._qkv_plan = None
        self._sliding = None
        device = core.w["final_norm"].device
        if (
            decode
            and pages is not None
            and self._fuse_local_rope
            and device.type == "cuda"
            and core.model_config.mapping.tp_size == 16
            and core.model_config.max_batch_size == 1
            and core.window == 512
        ):
            cfg = core.model_config.pretrained_config
            self._projections = DecodeProjectionPlan(device, self._enable_pdl)
            self._router_stream = torch.cuda.Stream(device=device)
            self._qkv_plan = QkvProjectionPlan(
                device, eps=cfg.rms_norm_eps, theta=core.theta, enable_pdl=self._enable_pdl
            )
            self._sliding = SlidingAttention(device, self._enable_pdl)
        if (
            pages is not None
            and core.attention_dp
            and device.type == "cuda"
            and ((decode and self._expert_ranks == 16) or (not decode and self._expert_ranks == 8))
        ):
            self._shared_stream = torch.cuda.Stream(device=device)
        self._replay = None if decode or core.attention_dp else PrefillAttentionReplay()

    def _projected_attention(
        self, md: TrtllmAttentionMetadata, x: torch.Tensor, positions: torch.Tensor
    ) -> LayerAttention | None:
        """Bind one verification block to the live page views used by this capture."""
        plan, pages, sliding = self._qkv_plan, self._pages, self._sliding
        if (
            plan is None
            or pages is None
            or sliding is None
            or not md.is_cuda_graph
            or md.num_contexts
            or md.num_seqs != 1
            or md.num_tokens != QUERY_ROWS
            or positions.dtype != torch.int32
            or positions.device != x.device
            or positions.shape != (QUERY_ROWS,)
            or not positions.is_contiguous()
            or not all(plan.supports(x, layer.qkv) for layer in self._layers)
        ):
            return None
        self._check_step_contract(md)
        step = pages.prepare(md)
        attend_local = sliding.bind(step.manager, step.tables, step.lengths)

        def attend(rows: torch.Tensor, out: torch.Tensor, i: int) -> torch.Tensor:
            layer = self._layers[i]
            operands = (rows, layer.qkv, self._qk_weight[i], plan)
            if layer.is_local:
                qkv = ergo_qkv(*operands, positions=positions)
                return attend_local(q=qkv, output=out, local_layer_idx=i)
            pool, index = step.pools[i]
            qkv = ergo_qkv(
                *operands,
                pool=pool,
                table=step.tables[index, :1],
                lengths=step.lengths,
                width=QUERY_ROWS,
            )
            # The projection already appended both global K and V to these pages.
            pages.attend(step, qkv, out, i, QUERY_ROWS, skip_append=True)
            return out

        return attend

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
            **_,
        ) -> torch.Tensor:
            pages.attend(step, q, output, local_layer_idx, predicted_tokens_per_seq)
            return output

        return global_attention, thop_attention

    def prepare(self, md: TrtllmAttentionMetadata, spec_metadata) -> AbstractContextManager[None]:
        assert self._replay is not None
        return self._replay.step(md.num_tokens, self._bind_layer_attention(md, spec_metadata))

    def _body_attention(self, md: TrtllmAttentionMetadata, spec_metadata) -> LayerAttention:
        if self._replay is not None and is_in_breakable_cuda_graph():
            return self._replay.layer
        return super()._body_attention(md, spec_metadata)


@PrefillCudaGraph.supported(when=lambda feature: not feature.compiles_decode)
class _PagedGlobalTarget(_Target):
    """Keep sliding layers native; pass global ops only the current manager's typed E4M3 pages."""

    def __init__(
        self,
        core: ErgoMxfp4DefaultModelingV2,
        layers: list[_LayerWeights],
        tp_sum: Callable[[torch.Tensor], torch.Tensor],
        *,
        decode: bool,
        bind_attention: Callable[[TrtllmAttentionMetadata, tuple[int, ...]], GlobalAttention],
    ) -> None:
        super().__init__(core, layers, tp_sum, decode=decode)
        self._bind_attention = bind_attention
        if (
            decode
            and not core.attention_dp
            and self._expert_ranks == 8
            and self._collective is not None
            and self._replica_plan is None
        ):
            self._shared_stream = torch.cuda.Stream(device=core.w["final_norm"].device)

    def _step_attention(
        self, md: TrtllmAttentionMetadata, write_floors: tuple[int, ...] | None = None
    ) -> tuple[Callable, Callable]:
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        manager = md.kv_cache_manager
        if not isinstance(manager, KVCacheManagerV2):
            raise ValueError("Global E4M3 attention requires the step's native V2 cache manager")
        if write_floors is None:
            write_floors = (0,) * md.num_contexts
        attend = self._bind_attention(md, write_floors)

        def global_attention(
            *,
            q: torch.Tensor,
            output: torch.Tensor,
            local_layer_idx: int,
            predicted_tokens_per_seq: int,
            kv_cache_block_offsets: torch.Tensor,
            **_,
        ) -> torch.Tensor:
            binding = manager.get_e4m3_attention_pages(local_layer_idx)
            table = kv_cache_block_offsets[binding.table_index, : md.num_seqs]
            return attend(q, output, binding.blocks, table, md, predicted_tokens_per_seq)

        return global_attention, thop_attention


@PrefillCudaGraph.supported(when=_breakable_prefill)
class _PagedPrefillTarget(_PagedGlobalTarget):
    """TP4 prefill: build the attention step outside the body the runner replaces on replay."""

    def __init__(
        self,
        core: ErgoMxfp4DefaultModelingV2,
        layers: list[_LayerWeights],
        tp_sum: Callable[[torch.Tensor], torch.Tensor],
        bind_attention: Callable[[TrtllmAttentionMetadata, tuple[int, ...]], GlobalAttention],
    ) -> None:
        super().__init__(core, layers, tp_sum, decode=False, bind_attention=bind_attention)
        self._replay = PrefillAttentionReplay()

    @contextmanager
    def prepare(
        self,
        md: TrtllmAttentionMetadata,
        spec_metadata,
        scope: AbstractContextManager[tuple[int, ...]],
    ) -> Iterator[None]:
        with scope as floors:
            attention = self._step_attention(md, floors)
            layer = self._bind_layer_attention(md, spec_metadata, attention)
            with self._replay.step(md.num_tokens, layer):
                yield

    def _body_attention(self, md: TrtllmAttentionMetadata, spec_metadata) -> LayerAttention:
        return self._replay.layer


class ModelingV2ErgoMxfp4Sm103Default(
    SpecDecOneEngineForCausalLM[ErgoMxfp4DefaultModelingV2, PretrainedConfig]
):
    step_targets = (_Target,)

    @classmethod
    def get_model_defaults(cls, llm_args) -> dict:
        # The LM head writes its fp32 accumulator. Rounded to bf16, logits around 10 are 0.06
        # apart: distinct tokens tie exactly, and greedy decoding picks between them by index.
        # An explicit `lm_head_output_dtype` still wins.
        return {"lm_head_output_dtype": "float32"}

    @staticmethod
    def _build_decoder(model_config: ModelConfig) -> ErgoMxfp4DefaultModelingV2:
        return ErgoMxfp4DefaultModelingV2(model_config)

    def __init__(self, model_config: ModelConfig) -> None:
        cfg = model_config.pretrained_config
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

    def _build_dspark(self, model_config: ModelConfig, spec_config) -> None:
        """The drafter's config (its checkpoint under the target's execution layout and KV
        dtype), the engine's DSpark drafter and worker, appended to the epilogue in that
        order: the steps `SpecDecOneEngineForCausalLM` takes for a standalone drafter, with
        the drafter's causality stated in its config."""
        from tensorrt_llm._torch.speculative import (
            get_spec_worker,
            should_use_separate_draft_kv_cache,
        )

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
        )
        self._enable_vocab_parallel_argmax(model_config, None)
        self.spec_worker.set_draft_model(draft_model)
        self.spec_worker.set_target_model(self)
        self.epilogue.append(self.spec_worker)

    def forward(
        self,
        attn_metadata: TrtllmAttentionMetadata,
        input_ids=None,
        position_ids=None,
        inputs_embeds=None,
        return_context_logits: bool = False,
        spec_metadata=None,
        resource_manager=None,
        **kwargs,
    ) -> torch.Tensor:
        with self.model.prefill_step(
            attn_metadata,
            spec_metadata,
            drafter=self.draft_model if self.spec_worker is not None else None,
        ):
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

    def post_load_weights(self) -> None:
        super().post_load_weights()
        self.model.post_load_weights()


class _StagedCore(ErgoMxfp4DefaultModelingV2):
    def __init__(self, model_config: ModelConfig, *, mixed_global: bool):
        super().__init__(model_config)
        self._mixed_global = mixed_global
        if mixed_global:
            self._declare_global_storage()

    def post_load_weights(self) -> None:
        tp_sum = _tp_sum(self)
        layers = _layer_views(self.w, self.dims, self.is_local)
        pages = None
        if self._mixed_global:
            from .paged_attention import GlobalAttention

            pages = GlobalAttention(
                self.model_config,
                [i for i, local in enumerate(self.is_local) if not local],
                self.w["final_norm"].device,
                self.dims.heads_kv,
                share_heads=self.attention_dp and self.model_config.mapping.world_size == 8,
            )
        self._prefill = _StagedTarget(self, layers, tp_sum, decode=False, pages=pages)
        self._decode = _StagedTarget(self, layers, tp_sum, decode=True, pages=pages)


class ModelingV2ErgoBreakablePrefill(ModelingV2ErgoMxfp4Sm103Default):
    """Two-tray BF16 DSpark with live prefill attention breaks."""

    step_targets = (_StagedTarget,)
    supports_prefill_cuda_graph = True

    @staticmethod
    def _build_decoder(model_config: ModelConfig) -> _StagedCore:
        return _StagedCore(model_config, mixed_global=False)


class ModelingV2ErgoMixedGlobalKV(ModelingV2ErgoBreakablePrefill):
    """Aggregate DSpark with BF16 queries and E4M3 global target KV."""

    runtime_hooks = DEFAULT_RUNTIME_HOOKS
    _tp16_draft = False

    @staticmethod
    def _build_decoder(model_config: ModelConfig) -> _StagedCore:
        return _StagedCore(model_config, mixed_global=True)

    def _build_dspark(self, model_config: ModelConfig, spec_config) -> None:
        super()._build_dspark(model_config, spec_config)
        mapping = model_config.mapping
        if (
            model_config.max_batch_size == 1
            and mapping.tp_size == 16
            and not mapping.enable_attention_dp
            and spec_config.max_draft_len == QUERY_ROWS - 1
        ):
            self._tp16_draft = True
            self.runtime_hooks = replace(
                self.runtime_hooks, skip_verify_row_gather=True, limit_per_layer_block_offsets=True
            )
            self.spec_worker.enable_ergo_draft(self.draft_model)
            if spec_config.enable_penalty:
                self.spec_worker.enable_fused_logit_edits()
            if (
                spec_config.use_rejection_sampling
                and spec_config.rejection_sample_method == "block"
            ):
                self.spec_worker.enable_fused_block_verify()
                if (
                    spec_config.enable_penalty
                    and spec_config.advanced_sampling_mode is AdvancedSamplingMode.FULL
                ):
                    self.spec_worker.enable_linear_rejection_sampling()

    def post_load_weights(self) -> None:
        super().post_load_weights()
        if self.spec_worker is None or not self._tp16_draft:
            return
        from tensorrt_llm._torch.speculative.ll_logits_ag import bind_tp16_logits_gather

        spec = self.spec_config
        if spec.enable_penalty:
            bind_tp16_logits_gather(self.lm_head, self.spec_worker)
        if (
            spec.use_rejection_sampling
            and spec.rejection_sample_method == "block"
            and spec.use_ancestral_draft_sampling
            and spec.advanced_sampling_mode is AdvancedSamplingMode.FULL
        ):
            self.spec_worker.enable_fused_ancestral_sampling(self.draft_model)


class ModelingV2ErgoMxfp4Sm103Paged(ModelingV2ErgoMxfp4Sm103Default):
    """Worker with native BF16 sliding/draft pools and unit-scale paged E4M3 global KV."""

    step_targets = (_PagedPrefillTarget, _PagedGlobalTarget)

    def _build_dspark(self, model_config: ModelConfig, spec_config) -> None:
        super()._build_dspark(model_config, spec_config)
        mapping = model_config.mapping
        if (
            mapping.tp_size == 8
            and not mapping.enable_attention_dp
            and spec_config.advanced_sampling_mode is AdvancedSamplingMode.FULL
        ):
            self.spec_worker.enable_tp_sample_sync()

    def __init__(self, model_config: ModelConfig) -> None:
        from ..kernels.paged_verify_launch import PAGE

        super().__init__(model_config)
        if self.draft_model is None or self.draft_model.block_size != QUERY_ROWS - 1:
            raise ValueError("Paged attention needs the trained DSpark block width")
        if not self.draft_model.reads_managed_ctx_pages(PAGE):
            raise ValueError(
                "Paged attention requires the loaded drafter to read managed context pages"
            )

    @staticmethod
    def requires_kv_cache_manager_v2(pretrained_config: PretrainedConfig | None = None) -> bool:
        return True

    @staticmethod
    def _build_decoder(model_config: ModelConfig) -> ErgoMxfp4DefaultModelingV2:
        from ..kernels.paged_verify_launch import HEAD_DIM, HEADS, MAX_UNITS, PAGE
        from ..ops.attention.mixed_global_attention import prepare_worker_paths

        cfg, mapping = model_config.pretrained_config, model_config.mapping
        tp = mapping.attn_tp_size
        if (
            mapping.enable_attention_dp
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

        def prepare(core: ErgoMxfp4DefaultModelingV2) -> GlobalAttentionPaths:
            return prepare_worker_paths(
                core.w["final_norm"].device,
                kv_heads=kv_heads,
                scratch_pages=(max_seq + PAGE - 1) // PAGE,
                max_batch=max_batch,
            )

        return ErgoMxfp4DefaultModelingV2(model_config, prepare_global_attention=prepare)


class ModelingV2ErgoPagedAttentionDP(ModelingV2ErgoMxfp4Sm103Paged):
    """Disaggregated worker with a complete set of global KV heads on each DP rank."""

    step_targets = (_StagedTarget,)
    runtime_hooks = DEFAULT_RUNTIME_HOOKS

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__(model_config)
        # The paged DP layout admits DEP8 context and DEP16 generation workers.
        if model_config.mapping.world_size == 8:
            self.runtime_hooks = replace(
                self.runtime_hooks, prefer_cached_prefix=True, retain_prefix_windows=True
            )

    @staticmethod
    def _build_decoder(model_config: ModelConfig) -> _StagedCore:
        if not model_config.mapping.enable_attention_dp:
            raise ValueError("Paged attention DP requires all KV heads on each rank")
        return _StagedCore(model_config, mixed_global=True)


class ModelingV2ErgoMxfp4Sm103PagedRecovery(ModelingV2ErgoMxfp4Sm103Paged):
    """Disaggregated context worker with recoverable target and standalone draft windows."""

    runtime_hooks = DEFAULT_RUNTIME_HOOKS

    def __init__(self, model_config: ModelConfig) -> None:
        spec = model_config.spec_config
        mapping = model_config.mapping
        if (
            mapping.attn_tp_size != 4
            or mapping.world_size != 4
            or mapping.moe_ep_size != mapping.tp_size
            or mapping.moe_tp_size != 1
            or spec is None
            or not spec.spec_dec_mode.is_dspark()
            or not spec.spec_dec_mode.use_one_engine()
            or spec.draft_is_embedded_in_target
            or spec.enable_confidence_scheduling
            or not spec.use_rejection_sampling
            or not spec.use_ancestral_draft_sampling
            or spec.block_size != QUERY_ROWS - 1
            or spec.tokens_per_gen_step != QUERY_ROWS
        ):
            raise ValueError(
                "Window recovery requires a TP4 context worker with a standalone linear DSpark drafter"
            )
        super().__init__(model_config)
        trained = self.draft_model.target_layer_ids
        if trained is None:
            raise ValueError("Window recovery needs the drafter's trained capture layers")
        plan = ErgoContextWindowPlan(
            self.model.window, tuple(self.model.is_local), tuple(trained), minimum_saving=8192
        )
        if not plan.matches_capture_layers(spec.target_layer_ids):
            raise ValueError("Resolved capture layers disagree with the drafter's projection order")
        # Publish only after the trained drafter and target layout agree; the allocator owns the live policy.
        self.runtime_hooks = replace(
            super().runtime_hooks or DEFAULT_RUNTIME_HOOKS, context_cache_plan=plan
        )
