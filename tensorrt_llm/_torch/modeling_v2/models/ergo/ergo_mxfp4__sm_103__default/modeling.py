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

The KV pool holds bf16, or fp8-e4m3 at scale 1.0 under `kv_cache_config.dtype: fp8`.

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
token's routes into the collective's message (`ergo_mxfp4_experts`). The projections
(`ergo_mm`) and the router logits (`ergo_router_logits`) each pick their kernel by the step:
a step of at most 16 rows captured into a CUDA graph projects on a small-batch GEMM, a step
of at most 15 rows computes its router logits as dot products, captured or not, and every
other step runs cuBLAS.

Under attention DP the attention, the dense block and the shared expert are complete on the
rank that holds the token, and only the routed experts cross ranks: the ranks' tokens are
gathered (`comm/allgather`), every rank routes the whole set and runs its own experts over
it, and `comm/reducescatter` sums the contributions back to the rank that owns each token.

Speculative decoding is the engine's standalone DSpark: a drafter checkpoint of its own and
the engine's worker, which verifies, accepts and drafts after this forward (the shell is a
`SpecDecOneEngineForCausalLM` that completes the drafter's config before the engine builds it).
The ModelCore's part is three things. A generation request arrives as `max_draft_len + 1`
rows, which the attention op is told. The residual stream after each layer the drafter
conditions on goes to the worker's capture buffer, which holds it in bf16. And the drafter
embeds its anchor and mask tokens with this model's embedding, `embed_tokens`.

Weights are ModelCore-owned and declared in the sibling weights.py.
"""

from typing import Callable, NamedTuple

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends.fmha.phased import get_spec_decoding_position_offsets
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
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
from tensorrt_llm._utils import get_hf_rope_theta, mpi_disabled
from tensorrt_llm.functional import AllReduceFusionOp
from tensorrt_llm.quantization.mode import QuantAlgo

from ..ops.activation.ergo_relu2 import ergo_relu2
from ..ops.attention.ergo_qk_norm import ergo_qk_norm
from ..ops.comm.ergo_mnnvl_sum import ergo_mnnvl_sum
from ..ops.gemm.ergo_mm import SMALL_ROWS, ergo_mm
from ..ops.moe.ergo_mxfp4_experts import ergo_mxfp4_experts
from ..ops.moe.ergo_router import DOT_ROWS, ergo_router, ergo_router_logits
from ..ops.residual.ergo_gated_residual import (
    ergo_feed_forward_join,
    ergo_gated_residual,
    ergo_prenorm,
    gate_coefficients,
)
from . import weights as _weights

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
    fc1_w: torch.Tensor | None
    fc1_s: torch.Tensor | None
    fc2_w: torch.Tensor | None
    fc2_s: torch.Tensor | None
    expert_norm: torch.Tensor | None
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
                fc1_w=moe("fc1_w"),
                fc1_s=moe("fc1_s"),
                fc2_w=moe("fc2_w"),
                fc2_s=moe("fc2_s"),
                expert_norm=moe("expert_norm"),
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
    def __init__(self, model_config: ModelConfig) -> None:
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

        self.dims = _weights.MODEL_WEIGHTS.dims(self)
        self.w = _weights.MODEL_WEIGHTS.declare(self.dims)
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
        self._prefill = _Target(self, layers, tp_sum, decode=False)
        self._decode = _Target(self, layers, tp_sum, decode=True)

    def _select_target(self, attn_metadata) -> "_Target":
        """Which Target runs this step.

        One host-side integer read and nothing else: a decode-only CUDA graph is a per-capture
        constant environment. A mixed batch -- context and generation rows in one step -- goes
        to prefill, so prefill is the general case and decode the specialization that may
        assume it has no context rows.
        """
        return self._decode if attn_metadata.num_contexts == 0 else self._prefill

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

        self._layers = layers
        self._tp_sum = tp_sum
        # fused_qk_norm_rope requires valid q/k norm weight tensors even when is_qk_norm=False,
        # where the values are unused.
        self._no_qk_norm = torch.zeros(cfg.head_dim, dtype=d.dtype, device=device)
        # The MoE kernel's three output-scale operands; MXFP4 weights with MXFP8 activations
        # leave them at 1.
        self._scale_ones = torch.ones(d.local_experts, dtype=torch.float32, device=device)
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

        self._check_step_contract(attn_metadata)
        step = self.step_args(attn_metadata)
        # Global layers take the no-window value; local layers take the checkpoint's window.
        # Both are host-derived per-capture constants.
        full_window = attn_metadata.max_seq_len
        pos = torch.reshape(position_ids, [-1])

        if inputs_embeds is None:
            h = nn.functional.embedding(input_ids, core.w["embed"])
        else:
            h = inputs_embeds
        h = h.float()
        num_tokens = h.shape[0]
        attn_out = torch.empty([num_tokens, d.q_width], dtype=dtype, device=h.device)
        dp_sizes = core._dp_sizes(attn_metadata, num_tokens)
        gen_rows = _rows_per_generation(attn_metadata, spec_metadata)
        # A step the engine runs for a CUDA graph: the warm-up forwards and the capture.
        captured = attn_metadata.is_cuda_graph
        pdl = self._enable_pdl

        x = ergo_prenorm(h, self._layers[0].norm1, eps, dtype)
        for i, L in enumerate(self._layers):
            # --- attention
            qkv = ergo_qk_norm(
                ergo_mm(x, L.qkv, _SMALL_GEMM_ROWS, captured, pdl),
                self._qk_weight[i],
                eps,
                d.heads_q,
                d.heads_kv,
                head_dim,
            )
            if L.is_local:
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
            attn_out = thop_attention(
                q=qkv,
                output=attn_out,
                local_layer_idx=i,
                num_heads=d.heads_q,
                num_kv_heads=d.heads_kv,
                head_size=head_dim,
                attention_sinks=None,
                attention_window_size=core.window if L.is_local else full_window,
                predicted_tokens_per_seq=gen_rows,
                quant_mode=core.quant_mode,
                kv_scale_orig_quant=self._kv_scale_orig_quant,
                kv_scale_quant_orig=self._kv_scale_quant_orig,
                **step,
                **_CALL_CONSTANTS,
            )
            o = self._tp_sum(ergo_mm(attn_out, L.o, _SMALL_GEMM_ROWS, captured, pdl))
            h, x = ergo_gated_residual(
                o, h, L.post_attn_norm, L.attn_branch, L.attn_residual, L.norm2, eps, dtype
            )
            # --- feed-forward
            next_norm = self._next_norm[i]
            if L.dense_up is not None:
                up = ergo_relu2(ergo_mm(x, L.dense_up, _SMALL_GEMM_ROWS, captured, pdl))
                f = self._tp_sum(ergo_mm(up, L.dense_down, _SMALL_GEMM_ROWS, captured, pdl))
                h, x = ergo_gated_residual(
                    f, h, L.post_ffn_norm, L.ffn_branch, L.ffn_residual, next_norm, eps, dtype
                )
                # No later layer rebinds these: `up` alone is 32768 wide a token.
                del up, f
            else:
                h, x = self._moe_feed_forward(L, x, h, next_norm, num_tokens, dp_sizes, captured)
            # The drafter conditions on the residual stream after this layer, before any norm.
            if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                spec_metadata.maybe_capture_hidden_states(i, h)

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A MoE layer's feed-forward sublayer for its input `x` `[T, H]` and the stream `h`:
        the next stream and the next sublayer's input. `dp_sizes` is `_dp_sizes` of the step.
        `captured` is whether the step runs for a CUDA graph."""
        core = self.core
        cfg = core.model_config.pretrained_config
        d = core.dims
        eps = cfg.rms_norm_eps
        dtype = d.dtype

        pdl = self._enable_pdl
        up = ergo_relu2(ergo_mm(x, L.shared_up, _SMALL_GEMM_ROWS, captured, pdl))
        shared = ergo_mm(up, L.shared_down, _SMALL_GEMM_ROWS, captured, pdl)
        # The rows the routed experts run over: this rank's, or under attention DP every
        # rank's, gathered so that the routing is the same on every rank.
        if core.attention_dp:
            x_route = allgather(x, dp_sizes, core.dp_group, core.dp_process_group)
        else:
            x_route = x
        route_rows = x_route.shape[0]
        logits = ergo_router_logits(x_route, L.router, _ROUTER_DOT_ROWS)
        ids, weights = ergo_router(logits, L.router_bias, d.top_k, cfg.moe_routed_scaling_factor)
        # Under attention TP a step within the bound is one call, and the experts' entry writes
        # the shared rows behind its sums: the routed partial sums and the shared partial
        # output, one message.
        append = shared if not core.attention_dp and route_rows <= _MOE_MAX_ROWS else None
        parts = []
        for start in range(0, route_rows, _MOE_MAX_ROWS):
            stop = min(start + _MOE_MAX_ROWS, route_rows)
            parts.append(
                ergo_mxfp4_experts(
                    x_route[start:stop],
                    ids[start:stop],
                    weights[start:stop],
                    L.fc1_w,
                    L.fc1_s,
                    L.fc2_w,
                    L.fc2_s,
                    self._scale_ones,
                    L.expert_norm,
                    d.num_experts,
                    d.top_k,
                    d.inter,
                    d.expert_offset,
                    d.local_experts,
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
        )


class ModelingV2ErgoMxfp4Sm103Default(
    SpecDecOneEngineForCausalLM[ErgoMxfp4DefaultModelingV2, PretrainedConfig]
):
    @classmethod
    def get_model_defaults(cls, llm_args) -> dict:
        # The LM head writes its fp32 accumulator. Rounded to bf16, logits around 10 are 0.06
        # apart: distinct tokens tie exactly, and greedy decoding picks between them by index.
        # An explicit `lm_head_output_dtype` still wins.
        return {"lm_head_output_dtype": "float32"}

    def __init__(self, model_config: ModelConfig) -> None:
        cfg = model_config.pretrained_config
        # DecoderModelForCausalLM's constructor, not SpecDecOneEngineForCausalLM's: that one
        # builds the drafter from its checkpoint's config as it is, and Ergo's needs one
        # field set first (`_build_dspark`). The attributes below are the ones it would have set;
        # the forward, the weight loading and the worker hooks stay the base's.
        DecoderModelForCausalLM.__init__(
            self,
            ErgoMxfp4DefaultModelingV2(model_config),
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
        draft_config.quant_config.kv_cache_quant_algo = (
            model_config.quant_config.kv_cache_quant_algo
        )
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

    def load_weights(
        self, weights: dict[str, torch.Tensor], *args: object, **kwargs: object
    ) -> None:
        _weights.MODEL_WEIGHTS.load(self, weights)

    def post_load_weights(self) -> None:
        super().post_load_weights()
        self.model.post_load_weights()
