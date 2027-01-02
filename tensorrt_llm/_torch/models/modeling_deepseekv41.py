# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 adapters for the V4 decoder and CSA2 attention.

Checkpoint-specific behavior (``<checkpoint>/inference/model.py``):

* Nonzero compression ratios, including unpooled ratio 1, use long-range RoPE.
* mHC uses ``hc_eps`` for Sinkhorn and ``rms_norm_eps`` for mixer statistics.
  Each sublayer consumes the previous sublayer's ``pre`` and forwards its own.
* The final ``pre`` collapses the stream to ``[N, hidden]`` without ``hc_head``.
* Engram uses sharded FP8 tables, keys-first WKV and an FP32 gate, without convolution.
* Dense checkpoint weights use FP8 with block-32 UE8M0 scales and V4.1 key names.

MoE routing, n-gram hashing and collapsed-logit processing reuse the shared code.
"""

import copy
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, cast

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._utils import (
    get_sm_version,
    is_blackwell_datacenter,
    mpi_disabled,
    normalize_disagg_role,
)
from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ..attention.backends.sparse.csa2.ced import prepare_ced_global_kv
from ..attention.backends.sparse.csa2.decoder_replay import (
    DecoderReplayPlan,
    enter_decoder_replay,
    enter_remote_tail_decoder,
    exit_decoder_replay,
    gather_replayed_rows,
    plan_decoder_replay,
    scatter_replayed_rows,
)
from ..attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
from ..attention.backends.sparse.csa2.module import DeepseekV41Attention as CSA2Attention
from ..attention.backends.sparse.csa2.module import MhcPrefillInput
from ..attention.backends.sparse.csa2.params import CSA2Mode
from ..autotuner import AutoTuner
from ..configs.deepseek_v41 import (
    DeepseekV41QuantLayout,
    assert_weight_layout,
    bounded_replay_tokens,
    decoder_bounded_replay_enabled,
    disagg_context_decoder_skipping_enabled,
    encoder_replay_enabled,
    engram_table_is_mxfp4,
    quant_role_for_weight_key,
)
from ..distributed import AllReduce, AllReduceParams, AllReduceStrategy, allgather
from ..model_config import ModelConfig
from ..modules.engram import (
    Engram,
    EngramPreReplayHook,
    ShardedFp8MultiHeadEmbedding,
    adp_exchange,
    engram_gate,
)
from ..modules.engram import functional as engram_functional
from ..modules.engram._fabric import table_share_key
from ..modules.engram.projection import EngramFp8Projection
from ..modules.mhc.hyper_connection import HCState, mHC
from ..modules.mhc.mhc_lowm import (
    LOWM_MAX_TOKENS,
    MMA_SYNC_MAX_TOKENS,
    Csa2ObMhc,
    MoeCombinePlane,
    MoeSharedAdd,
    MoeUnfinalized,
    ReplicaLamportWorkspace,
    mhc_allreduce_post_collapse_norm,
    mhc_lamport_allreduce,
    mhc_post_collapse_norm,
    mhc_split_enabled,
)
from ..modules.multi_stream_utils import do_multi_stream
from ..moe.fused_moe.impl_contract import MOE_DECODE_OPTIONS, MoEDecodeOptions
from ..moe.fused_moe.moe_scheduler import routes_padding_nowhere
from ..pyexecutor.breakable_cuda_graph import eager_on_graph, is_in_breakable_cuda_graph
from ..pyexecutor.runtime_hooks import RuntimeHooks
from ..speculative import SpecMetadata
from ..speculative.dspark import DSparkSpecMetadata
from ..utils import AuxStreamType, Fp4QuantizedTensor, MxFp8QuantizedTensor, decode_stream_priority
from .checkpoints.base_weight_loader import ConsumableWeightsDict
from .deepseekv41_decoder_graph import (
    ENCODER_MAX_PAD,
    DecoderPassGraph,
    EncoderPassGraph,
    PassGraphPool,
    PassRows,
)
from .modeling_deepseekv4 import (
    DeepseekV4DecoderLayer,
    DeepseekV4ForCausalLM,
    DeepseekV4Model,
    DeepseekV4WeightLoader,
    _deepseek_v4_layer_compress_ratio,
    _deepseek_v4_pos_embd_params,
    _has_raw_deepseek_v4_keys,
    _remap_deepseek_v4_checkpoint_keys,
    weight_dequant,
)
from .modeling_utils import register_auto_model

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import EngramFabricConfig, TorchLlmArgs

    from ..distributed.ep2_ctx_p2p import Ep2EngramDirectHandle
    from ..distributed.ll_allgather import LowLatencyAllGather
    from ..pyexecutor.llm_request import LlmRequest


def _engram_history_text_mask(request: "LlmRequest", start: int, end: int) -> list[bool] | None:
    """Mark text positions in a bounded lookback using request image spans."""
    positions = getattr(request, "multimodal_positions", None)
    lengths = getattr(request, "multimodal_lengths", None)
    if positions is None and lengths is None:
        params = getattr(request, "py_disaggregated_params", None)
        positions = getattr(params, "multimodal_positions", None)
        lengths = getattr(params, "multimodal_lengths", None)
    if positions is None or lengths is None:
        return None
    mask = [True] * (end - start)
    for image_start, length in zip(positions, lengths, strict=True):
        for position in range(max(start, image_start), min(end, image_start + length)):
            mask[position - start] = False
    return mask


# ---------------------------------------------------------------------------
# 1. Per-layer RoPE
# ---------------------------------------------------------------------------


def _deepseek_v41_pos_embd_params(
    config: PretrainedConfig,
    model_config: ModelConfig,
    layer_idx: Optional[int],
    predicted_tokens_per_seq: int = 1,
    *,
    long_range: Optional[bool] = None,
):
    """Use long-range RoPE for every nonzero ratio, including unpooled ratio 1."""
    ratio = _deepseek_v4_layer_compress_ratio(config, model_config, layer_idx)
    return _deepseek_v4_pos_embd_params(
        config,
        model_config,
        layer_idx,
        predicted_tokens_per_seq,
        long_range=(ratio != 0) if long_range is None else long_range,
    )


class DeepseekV41Attention(CSA2Attention):
    """Adapt the model's decoder contract to the independent CSA2 component."""

    q_b_norm_enabled = False

    def __init__(self, model_config, layer_idx, aux_stream_dict=None, reduce_output=True):
        config = model_config.pretrained_config
        sparse_config = model_config.sparse_attention_config
        if sparse_config is None:
            raise ValueError("DeepSeek-V4.1 requires CSA2 sparse attention configuration")
        params = sparse_config.to_sparse_params(pretrained_config=config)
        positional = _deepseek_v41_pos_embd_params(config, model_config, layer_idx)
        super().__init__(
            params.layout,
            layer_idx,
            positional,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            rope_head_dim=config.qk_rope_head_dim,
            q_lora_rank=config.q_lora_rank,
            o_lora_rank=config.o_lora_rank,
            num_groups=config.o_groups,
            index_heads=config.index_n_heads,
            index_head_dim=config.index_head_dim,
            eps=config.rms_norm_eps,
            mapping=model_config.mapping,
            sparse_params=params,
            projection_quantization="mxfp8",
            aux_stream=(aux_stream_dict or {}).get(AuxStreamType.MlaCompressor),
            allreduce_strategy=model_config.allreduce_strategy,
            kv_cache_dtype=model_config.extra_attrs.get("kv_cache_dtype", "auto"),
            use_cute_dsl_blockscaling_bmm=model_config.use_cute_dsl_blockscaling_bmm,
            use_cute_dsl_bf16_bmm=model_config.use_cute_dsl_bf16_bmm,
        )
        self.pos_embd_params = positional
        self.sparse_params = params
        self.reduce_output = reduce_output
        self.o_b_proj.reduce_output = reduce_output

    def forward(
        self,
        position_ids,
        hidden_states,
        attn_metadata,
        all_reduce_params=None,
        hidden_states_mxfp8=None,
        row_split: PassRows | None = None,
        live_rows: PassRows | None = None,
        after_live_rows: Callable[[], None] | None = None,
        streamk_mhc: Csa2ObMhc | None = None,
        **kwargs,
    ):
        """``row_split`` (decoder-pass graphs) keeps the row-wise projections in the graph;
        ``live_rows`` (encoder-pass graphs) runs the whole module on the live rows, followed by
        ``after_live_rows`` in the same eager break."""
        # O-B's TP reduction takes the caller's parameters, e.g. an early PDL trigger.
        self.o_b_all_reduce_params = all_reduce_params
        try:
            return self._forward(
                position_ids,
                hidden_states,
                attn_metadata,
                all_reduce_params,
                hidden_states_mxfp8,
                row_split,
                live_rows,
                after_live_rows,
                streamk_mhc,
                **kwargs,
            )
        finally:
            self.o_b_all_reduce_params = None

    def _forward(
        self,
        position_ids,
        hidden_states,
        attn_metadata,
        all_reduce_params,
        hidden_states_mxfp8,
        row_split: PassRows | None,
        live_rows: PassRows | None,
        after_live_rows: Callable[[], None] | None,
        streamk_mhc: Csa2ObMhc | None,
        **kwargs,
    ):
        if kwargs.get("lora_params") is not None:
            raise NotImplementedError("DeepSeek-V4.1 CSA2 does not implement attention LoRA")
        # TP reduction is owned by the row-parallel output projection; ``enable_allreduce=False``
        # (plain path only) returns this rank's partial sum for a consumer that reduces it.
        positions = position_ids.reshape(-1).to(torch.int32)
        if row_split is not None:
            projected = self.project_rows(hidden_states, positions)
            attended = torch.empty_like(projected[0])

            def attend_live_rows(*args):
                self.attend_rows(*args, attn_metadata=row_split.attn_metadata, rows=row_split.rows)

            eager_on_graph(attend_live_rows)(hidden_states, positions, *projected, attended)
            return self._project_output(attended, positions)
        if live_rows is not None or is_in_breakable_cuda_graph():
            return self._forward_live_rows(
                hidden_states, positions, attn_metadata, live_rows, after_live_rows
            )
        partial = (
            all_reduce_params is not None
            and not all_reduce_params.enable_allreduce
            and self.o_b_proj.reduce_output
        )
        if not partial:
            return super().forward(
                hidden_states,
                positions,
                attn_metadata,
                hidden_states_mxfp8=hidden_states_mxfp8,
                streamk_mhc=streamk_mhc,
            )
        self.o_b_proj.reduce_output = False
        try:
            return super().forward(
                hidden_states,
                positions,
                attn_metadata,
                hidden_states_mxfp8=hidden_states_mxfp8,
                streamk_mhc=streamk_mhc,
            )
        finally:
            self.o_b_proj.reduce_output = True

    def _forward_live_rows(self, hidden_states, positions, attn_metadata, live_rows, after=None):
        """Keep a graph's padded shape while CSA2 attends only the live query rows, in an eager
        break: those of ``live_rows``, else the step's own. Padding rows come out zero."""
        output = torch.empty_like(hidden_states)
        # Graph replays run this eager break outside forward: keep the caller's O-B parameters.
        params = self.o_b_all_reduce_params

        def forward_live_rows(states, positions, destination):
            if live_rows is None:
                rows, metadata = attn_metadata.num_tokens, attn_metadata
            else:
                rows, metadata = live_rows.rows, live_rows.attn_metadata
            if rows > states.shape[0]:
                raise ValueError("CSA2 query rows exceed the padded graph input")
            if rows:
                previous, self.o_b_all_reduce_params = self.o_b_all_reduce_params, params
                try:
                    super(DeepseekV41Attention, self).forward(
                        states[:rows], positions[:rows], metadata, out=destination[:rows]
                    )
                finally:
                    self.o_b_all_reduce_params = previous
            if rows < destination.shape[0]:
                destination[rows:].zero_()
            if after is not None:
                after()

        eager_on_graph(forward_live_rows)(hidden_states, positions, output)
        return output

    def _rename_and_validate_weights(
        self, raw: Dict[str, Any]
    ) -> tuple[dict[str, torch.Tensor], set[str], set[str]]:
        renamed: dict[str, torch.Tensor] = {}
        stems = {
            "q_a_proj": "wq_a",
            "q_b_proj": "wq_b",
            "kv_a_proj_with_mqa": "wkv",
            "q_a_layernorm": "q_norm",
            "kv_a_layernorm": "kv_norm",
            "o_b_proj": "wo_b",
        }
        for key, value in raw.items():
            if key == "o_a_proj":
                key = "wo_a.weight"
            elif key.startswith("o_a_proj."):
                key = "wo_a." + key[len("o_a_proj.") :]
            else:
                head, sep, tail = key.partition(".")
                key = stems.get(head, head) + sep + tail
            renamed[key] = value[:] if not isinstance(value, torch.Tensor) else value
        aliases = {
            "o_a_proj": "wo_a.weight",
            "o_b_proj.weight": "wo_b.weight",
            "index_wq_b.weight": "indexer.wq_b.weight",
            "index_weights_proj.weight": "indexer.weights_proj.weight",
            "index_wk.weight": "indexer.wk.weight",
            "index_k_norm.weight": "indexer.k_norm.weight",
        }
        expected = {
            aliases.get(name, name)
            for name, _ in self.named_parameters()
            if not name.endswith("weight_scale")
        }
        native = getattr(self, "projection_quantization", "bf16") == "mxfp8"
        native_scale_weights = {
            "wq_a.weight",
            "wq_b.weight",
            "wkv.weight",
            "indexer.wq_b.weight",
            "wo_b.weight",
            "wo_a.weight",
        }
        scales = {
            key.removesuffix("weight") + "weight_scale_inv"
            for key in expected
            if key.endswith("weight")
            and (
                (native and key in native_scale_weights)
                or (key in renamed and renamed[key].dtype == torch.float8_e4m3fn)
            )
        }
        return renamed, expected, scales

    def missing_checkpoint_keys(self, raw: Dict[str, Any]) -> list[str]:
        renamed, expected, scales = self._rename_and_validate_weights(raw)
        return sorted((expected | scales) - set(renamed))

    def load_weights(self, weights):
        """Load one complete attention subtree with exact key coverage."""
        if len(weights) != 1:
            raise ValueError("CSA2 attention expects one checkpoint weight dictionary")
        renamed, expected, scales = self._rename_and_validate_weights(weights[0])
        extras = set(renamed) - expected - scales
        if extras:
            raise ValueError(f"CSA2 attention weights have no consumer: {sorted(extras)}")
        missing = sorted((expected | scales) - set(renamed))
        if missing:
            raise ValueError(f"CSA2 attention weights are missing required keys: {missing}")
        self.load_hf_weights(renamed)
        self._checkpoint_loaded_keys = frozenset(weights[0])


# ---------------------------------------------------------------------------
# 5. Engram
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _AttentionDPEngramEmbeddings:
    """This rank's table shard looked up for its exchange group's tokens, in rank order."""

    embeddings: torch.Tensor
    local_start: int
    local_num_tokens: int
    all_rank_num_tokens: tuple[int, ...]


# ``engram_embeddings`` of a layer in an encoder-pass graph: the forward's lookup, applied to the
# live rows in an eager break.
_LIVE_ENGRAM = object()

# Context-overlap schedule measured on GB300: Engram layer -> (the layer whose attention issues
# its exchange and projection, its lookup's CTA cap or None for half the SMs).
_ENGRAM_CONTEXT_SCHEDULE = {1: (0, None), 14: (6, 32)}

# Native attention DP, measured with TP8/EP8 on eight GB300s. Each lookup
# starts at the listed layer and projects just after the preceding attention.
_ENGRAM_ADP_SCHEDULE = {1: 0, 14: 6}
_ENGRAM_ADP_MIN_ROWS = 24
_ENGRAM_ADP_HASH_MAX_ROWS = 192
_ENGRAM_ADP_MAX_ROWS = 512
_ENGRAM_FP4_MIN_ROWS = 4096

# Decode-graph Engram projections launched ahead of their layers (``_engram_projection_schedule``)
# serve batches up to this many rows, speculative verification included.
_ENGRAM_PRECOMPUTE_MAX_ROWS = 64
# Batches with fewer tokens on the busiest rank, decode included, keep the model-stream path.
_ENGRAM_CONTEXT_MIN_TOKENS = 256
# MoE calls of up to this many rows (decode sizes, where the 8-row FC2 cubin tiles run in rounds) take the CuTe DSL
# FC2 (MoEDecodeOptions.cute_fc2_rows).
_MOE_CUTE_FC2_ROWS = 16
# On SM103, native low-M tcgen05 FC1/FC2 kernels serve un-finalized attention-TP MoE calls up to this many rows
# (MoEDecodeOptions.sm103_lowm_moe_rows).
_MOE_SM103_LOWM_ROWS = 48


@dataclass(frozen=True)
class _StagedEngramLookup:
    """Packed MXFP8 table rows of the exchange group's tokens."""

    rows: Optional[torch.Tensor]
    all_rank_num_tokens: tuple[int, ...]
    direct_p2p_info: Optional["Ep2EngramDirectHandle"] = None


class _EngramKvShard:
    """This rank's column shard ``[rows, out / tp]`` of a precomputed WKV projection; the Engram
    layer gathers the shards of all ranks (rank order) into ``[rows, out]``."""

    __slots__ = ("shard",)

    def __init__(self, shard: torch.Tensor) -> None:
        self.shard = shard


# Row counts up to which the initial one-hot ``pre`` mix is a kept, read-only buffer.
_STATIC_PRE_MIX_MAX_ROWS = 64
# SM107 pairs the small TP8 WKV projections and gathers on the consuming stream.
_SM107_ENGRAM_PAIR_MAX_ROWS = 8
# Grid cap of the Engram-stream WKV pair gather, which spins beside layer 0: that layer's all-reduce
# boundaries (and resident PDL dependents) need free SMs on every rank, or ranks deadlock.
_ENGRAM_WKV_GATHER_SIDE_MAX_PROGRAMS = 16


class _EngramKvPair:
    """Two Engram layers' WKV shards ``[rows, out / tp]``, gathered once for both consumers."""

    __slots__ = ("gathered", "event", "_pending")

    def __init__(
        self,
        gathered: tuple[torch.Tensor, torch.Tensor] | None,
        event: torch.cuda.Event,
        pending: Optional[tuple["LowLatencyAllGather", tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> None:
        self.gathered = gathered
        self.event: torch.cuda.Event | None = event
        self._pending = pending

    @classmethod
    def on_first_use(
        cls,
        gather: "LowLatencyAllGather",
        shards: tuple[torch.Tensor, torch.Tensor],
        ready: torch.cuda.Event,
    ) -> "_EngramKvPair":
        """Defer the gather until the consuming stream joins both projections."""
        return cls(None, ready, (gather, shards))

    @classmethod
    def launch_on(
        cls,
        gather: "LowLatencyAllGather",
        shards: tuple[torch.Tensor, torch.Tensor],
        stream: torch.cuda.Stream,
        event: torch.cuda.Event,
    ) -> "_EngramKvPair":
        """Gather the pair on ``stream``, behind both projections already queued there."""
        # Every rank orders its gathers alike: the lookup pair feeds the projections, and the next
        # forward's lookup gather waits for lookups queued behind this one.
        caller = torch.cuda.current_stream()
        programs = gather.pair_programs(*shards, max_programs=_ENGRAM_WKV_GATHER_SIDE_MAX_PROGRAMS)
        with torch.cuda.stream(stream):
            gathered = gather.gather_pair(*shards, max_programs=programs)
            if gathered is None:
                raise RuntimeError(
                    "Engram WKV shard pair is not supported by the peer-memory gather"
                )
            event.record()
        for out in gathered:
            out.record_stream(caller)
        return cls(gathered, event)

    def take(self, index: int) -> torch.Tensor:
        """Layer ``index``'s gathered ``[rows, out]``, on the current stream."""
        if self.event is not None:
            # The first reader joins; later readers run after it on the same stream.
            torch.cuda.current_stream().wait_event(self.event)
            self.event = None
        if self._pending is not None:
            gather, shards = self._pending
            # The shards were allocated on the projection stream. This stream owns their
            # final read, including when the pair has crossed a prologue stream.
            consumer = torch.cuda.current_stream()
            for shard in shards:
                shard.record_stream(consumer)
            self.gathered = gather.gather_pair(*shards)
            self._pending = None
        if self.gathered is None:
            raise RuntimeError("Engram WKV shard pair is not supported by the peer-memory gather")
        return self.gathered[index]


class _EngramKvPairShard:
    """One layer's entry of an ``_EngramKvPair`` in the forward's precomputed-kv dict."""

    __slots__ = ("pair", "index")

    def __init__(self, pair: _EngramKvPair, index: int) -> None:
        self.pair = pair
        self.index = index


class _PrologueFork:
    """A captured decode step's embedding and stacked residual, launched on the prologue stream from
    the step's mark (``DeepseekV41Model.mark_prologue_start``), beside the input corrections."""

    __slots__ = ("inputs_embeds", "_residual", "_done", "_model")

    def __init__(self, model: "DeepseekV41Model", input_ids: torch.Tensor) -> None:
        self._model = model
        stream = model._prologue_stream
        stream.wait_event(model._prologue_start)
        with torch.cuda.stream(stream):
            self.inputs_embeds = model.embed_tokens(input_ids)
            self._residual = torch.stack([self.inputs_embeds] * model.hc_mult, dim=1)
            self._done = torch.cuda.Event()
            self._done.record()

    def join(self, engram_embeddings: dict | None) -> torch.Tensor:
        """The stacked residual, once the current stream waits for it."""
        if self._done is not None:
            caller = torch.cuda.current_stream()
            caller.wait_event(self._done)
            self._done = None
            for tensor in (self.inputs_embeds, self._residual):
                tensor.record_stream(caller)
            # The join's edges must land on a plain launch: a PDL kernel would make them programmatic.
            if (
                engram_embeddings is None
                or self._model._engram_lookup_pair(0, engram_embeddings)[1] is None
            ):
                self._residual.new_zeros(1)
        return self._residual


def _wkv_shard_projection(proj: EngramFp8Projection, rank: int, tp: int) -> EngramFp8Projection:
    """Output rows ``[rank * out / tp, (rank + 1) * out / tp)`` of ``proj`` as a projection of
    their own: the E4M3 weight rows are a view of ``proj``'s, the scales a copy of its rows."""
    rows = proj.out_features // tp
    with torch.device(proj.weight.device):
        shard = EngramFp8Projection(proj.in_features, rows, proj.dtype)
    shard.weight = nn.Parameter(
        proj.weight.data[rank * rows : (rank + 1) * rows], requires_grad=False
    )
    # The engine tunes the MXFP8 methods of the module tree, which the shard is not part of.
    shard.quant_method = proj.quant_method
    _copy_wkv_shard_scales(shard, proj, rank)
    return shard


def _copy_wkv_shard_scales(
    shard: EngramFp8Projection, proj: EngramFp8Projection, rank: int
) -> None:
    """Copy ``shard``'s rows of ``proj``'s UE8M0 scales, de-interleaved and interleaved again for
    the shard, into its scales in place."""
    rows = shard.out_features
    sf_rows = -(-proj.out_features // 128) * 128
    sf_cols = -(-(proj.in_features // 32) // 4) * 4
    scales = torch.ops.trtllm.block_scale_interleave_reverse(
        proj.weight_scale.data.view(torch.uint8).view(sf_rows, sf_cols)
    )
    shard.weight_scale.data.copy_(
        torch.ops.trtllm.block_scale_interleave(
            scales[rank * rows : (rank + 1) * rows, : proj.in_features // 32].contiguous()
        ).view(-1)
    )


@dataclass(frozen=True)
class _WkvShardProjection:
    """A rank's WKV column shard, kept out of the module tree: its weight views ``kv_proj``'s."""

    proj: EngramFp8Projection


@dataclass(frozen=True)
class _PrecomputedEngramKV:
    kv: torch.Tensor


@dataclass(frozen=True)
class _ExchangedEngramLookup:
    """The peer-memory Engram exchange: one layer's lookup whose rows the owners push into this
    rank's peer buffer (``modules.engram.adp_exchange``); ``receive`` waits for them on the current
    stream, which must already wait on the layer's lookup event (this rank's push)."""

    exchange: adp_exchange.EngramAdpExchange
    round: adp_exchange.ExchangeRound
    layer_index: int

    @property
    def local_num_tokens(self) -> int:
        return self.round.local_count

    def receive(self, *, zero_copy: bool = False) -> torch.Tensor:
        return self.exchange.receive(self.round, self.layer_index, zero_copy=zero_copy)


# Minimum allocated GPU KV-cache quota (16 GiB) required per rank before lazily allocating the
# engine-owned EP=2 P2P symmetric buffers (up to 428 MiB payload / 432 MiB IPC-rounded per rank at
# 32,768 max_num_tokens for 24 heads, scaled down proportionally with max_num_tokens — e.g. ~52 MiB
# at 4,096 tokens). Distinguishes live serving from memory-profiling passes and avoids allocating
# peer memory out of tightly constrained KV pools.
_ENGRAM_EP2_P2P_MIN_KV_QUOTA_BYTES = 16 << 30
# Maximum consecutive zero-quota context-overlap calls (profiling passes) before latching False.
_ENGRAM_EP2_P2P_MAX_ZERO_QUOTA_PROBES = 2


def _align16_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    """Return a contiguous tensor guaranteed 16-byte aligned in eager mode for vector loads."""
    out = tensor.contiguous()
    if not torch.compiler.is_compiling() and out.numel() > 0 and (out.data_ptr() & 15) != 0:
        out = out.clone()
    return out


def _engram_table_share_key(checkpoint_dir: Optional[str], layer_id: int) -> Optional[str]:
    """Identify a layer's Engram table by the checkpoint file that holds it: path, device, inode, size
    and mtime; None if the checkpoint index does not name that file."""
    if not checkpoint_dir:
        return None
    root = Path(checkpoint_dir)
    name = f"layers.{layer_id}.engram.embed.weight"
    try:
        with open(root / "model.safetensors.index.json") as index:
            shard = json.load(index).get("weight_map", {}).get(name)
        if shard is None:
            return None
        path = (root / shard).resolve(strict=True)
        return table_share_key(path, layer_id)
    except (OSError, ValueError) as error:
        logger.debug(f"Engram layer {layer_id} keeps a private table: {error}")
        return None


class DeepseekV41Engram(Engram):
    """Pinned-CPU FP8 or MXFP4 (``table_mxfp4``) lookup, keys-first WKV and FP32 gating, without
    convolution.

    WKV splits as ``[hc_mult * dim, dim] -> (keys, value)``. Table scales are
    UE8M0 per 32 values; the gate and residual update cast only at the output.
    The gate folds ``q_weight * k_weight`` into a cached FP32 product.
    Processes of one node that pass the same ``table_share_key`` share the table.
    """

    def __init__(
        self,
        layer_id: int,
        config,
        vocab_sizes_flat: Optional[List[int]] = None,
        stream: Optional[torch.cuda.Stream] = None,
        mapping: Optional[Mapping] = None,
        fp8_block_size: int = 32,
        allreduce_strategy: AllReduceStrategy = AllReduceStrategy.AUTO,
        table_share_key: Optional[str] = None,
        table_mxfp4: bool = False,
        fabric_config: Optional["EngramFabricConfig"] = None,
    ):
        # The base constructor calls _make_multi_head_embedding with these fields.
        self.mapping = mapping
        self.tp_size = 1 if mapping is None else mapping.tp_size
        self.tp_rank = 0 if mapping is None else mapping.tp_rank
        self.enable_attention_dp = (
            mapping is not None and mapping.enable_attention_dp and self.tp_size > 1
        )
        self.fp8_block_size = fp8_block_size
        # Ranks [exchange_start, exchange_start + exchange_size) hold all heads and swap token rows.
        self.exchange_start, self.exchange_size = 0, self.tp_size
        self.table_share_key = table_share_key
        self.table_mxfp4 = table_mxfp4
        self.fabric_config = fabric_config

        super().__init__(
            layer_id=layer_id,
            config=config,
            vocab_sizes_flat=vocab_sizes_flat,
            stream=stream,
        )
        self.register_buffer("_gate_norm_product", None, persistent=False)
        self._context_lookup_event = torch.cuda.Event() if stream is not None else None
        # This rank's WKV column shard for projections launched ahead of the layer
        # (``set_wkv_shard``); None projects the replicated WKV.
        self._kv_shard: Optional[_WkvShardProjection] = None
        self._kv_shard_limit_logged = False

        # Row shards use the model's all-reduce strategy; head shards use all-gather.
        self.embed_all_reduce = None
        if mapping is not None and self.tp_size > 1 and not self.multi_head_embedding.shard_heads:
            embedding_mapping = mapping
            if self.enable_attention_dp:
                # Table shards still reduce over the full TP group under attention DP.
                embedding_mapping = copy.copy(mapping)
                embedding_mapping.enable_attention_dp = False
            self.embed_all_reduce = AllReduce(
                mapping=embedding_mapping, strategy=allreduce_strategy, dtype=config.dtype
            )
        # Attention-DP head shards can send each rank only its tokens' rows; the exchange needs
        # the MPI-created TP communicator.
        self.exchanges_token_rows = (
            self.enable_attention_dp
            and self.multi_head_embedding.shard_heads
            and not mpi_disabled()
        )
        # One-launch peer-memory all-gather of the head shards (``set_ll_allgather``), else NCCL.
        self._ll_allgather = None

    @torch.no_grad()
    def cache_derived_state(self) -> None:
        if self.query_norm_weight.is_meta or self.key_norm_weight.is_meta:
            return
        product = self.query_norm_weight.float() * self.key_norm_weight.float()
        existing = self._gate_norm_product
        if (
            existing is not None
            and existing.shape == product.shape
            and existing.dtype == product.dtype
            and existing.device == product.device
        ):
            existing.copy_(product)
        else:
            self._gate_norm_product = product.contiguous()

    def post_load_weights(self) -> None:
        self.cache_derived_state()

    @torch.no_grad()
    def warmup_kernels(self) -> None:
        """Compile both residual-gate variants without projections or collectives."""
        if not self.query_norm_weight.is_cuda:
            return
        hc, dim = self.query_norm_weight.shape
        hidden = self.query_norm_weight.new_zeros((1, hc, dim))
        kv = self.query_norm_weight.new_zeros((1, (hc + 1) * dim))
        # Token count only changes the launch grid, not the compiled signature.
        for product in (None, self._gate_norm_product):
            engram_gate(
                hidden,
                kv,
                self.query_norm_weight,
                self.key_norm_weight,
                self.norm_eps,
                add_residual=True,
                norm_weight_product=product,
            )

    def _apply(self, fn, recurse: bool = True):
        # A module dtype conversion must not narrow the FP32 product.
        self._gate_norm_product = None
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._gate_norm_product = None
        return super()._load_from_state_dict(*args, **kwargs)

    def _make_multi_head_embedding(self, list_of_N: List[int], D: int) -> nn.Module:
        """Shard the FP8 or MXFP4 table without changing hash indices or checkpoint keys.

        Head count and TP size select the cut; table shards stay in pinned CPU memory.
        """
        num_heads = len(list_of_N)
        if self.enable_attention_dp and num_heads % self.tp_size and not mpi_disabled():
            # Head shards over the largest rank group that divides both, one copy per group.
            divisors = [d for d in range(2, self.tp_size) if self.tp_size % d == 0]
            self.exchange_size = max(
                (d for d in divisors if num_heads % d == 0), default=self.tp_size
            )
            self.exchange_start = self.tp_rank - self.tp_rank % self.exchange_size
        fabric = self.fabric_config
        if fabric is not None and self.mapping is not None:
            group_size = self.exchange_size // fabric.shard_count(self.exchange_size)
            if self.mapping.gpus_per_node % group_size:
                raise ValueError(
                    f"Engram export group size {group_size} must divide "
                    f"gpus_per_node={self.mapping.gpus_per_node}"
                )
        return ShardedFp8MultiHeadEmbedding(
            list_of_N=list_of_N,
            D=D,
            block_size=self.fp8_block_size,
            dtype=self.config.dtype,
            tp_size=self.exchange_size,
            tp_rank=self.tp_rank - self.exchange_start,
            share_key=self.table_share_key,
            mxfp4=self.table_mxfp4,
            fabric_config=fabric,
            replica=self.exchange_start // self.exchange_size,
        )

    def _exchange_ranks(self) -> list[int]:
        """Global ranks of this rank's exchange group."""
        start = self.exchange_start
        return list(self.mapping.tp_group[start : start + self.exchange_size])

    def _make_short_conv(self) -> None:
        return None

    def _make_kv_projection(self, in_features: int, out_features: int) -> nn.Module:
        return EngramFp8Projection(in_features, out_features, self.config.dtype)

    def _combine_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Reassemble per-rank contributions into ``[T, H * D]``.

        Equal contiguous head shards concatenate; zero-masked row shards sum.
        """
        if self.embed_all_reduce is not None:
            return self.embed_all_reduce(
                embeddings, all_reduce_params=AllReduceParams(enable_allreduce=True)
            )
        if self.multi_head_embedding.shard_heads:
            if self._ll_allgather is not None:
                gathered = self._ll_allgather.gather(embeddings)
                if gathered is not None:
                    return gathered
            return allgather(embeddings, self.mapping, dim=-1)
        return embeddings

    def set_ll_allgather(self, gather) -> None:
        """Gather the head shards with ``gather`` (a ``LowLatencyAllGather`` of this TP group)
        wherever it takes the shard, instead of the NCCL all-gather."""
        self._ll_allgather = gather

    def _local_token_embeddings(self, lookup: _AttentionDPEngramEmbeddings) -> torch.Tensor:
        """Combine every table shard's rows of this rank's tokens into ``[T, H * D]``; an idle
        rank still sends its shard's rows."""
        rows = lookup.embeddings
        if not rows.shape[0]:
            return rows
        if self.exchanges_token_rows:
            shards = torch.ops.trtllm.alltoallv_tokens(
                rows,
                list(lookup.all_rank_num_tokens),
                self._exchange_ranks(),
                self.tp_rank - self.exchange_start,
            )
            # Source-major shards concatenate in head order.
            return torch.cat(shards.unbind(), dim=-1)
        combined = self._combine_embeddings(rows)
        return combined.narrow(0, lookup.local_start, lookup.local_num_tokens)

    def set_wkv_shard(self) -> bool:
        """Projections launched ahead of this layer compute this rank's contiguous ``out / tp`` WKV
        columns, gathered by the peer-memory gather before the gate: every column is the same
        product of the same weight row as in the replicated projection.

        Needs the peer-memory gather, the native MXFP8 WKV and shards of whole 128-row scale
        blocks. A later call (a reload) refreshes the shard's scales in place, where captured graphs
        read them. Returns whether the shard is in use.
        """
        proj = self.kv_proj
        if (
            not proj.quant_method.use_cutlass
            or proj.out_features % self.tp_size
            or (proj.out_features // self.tp_size) % 128
        ):
            return False
        if self._kv_shard is None:
            self._kv_shard = _WkvShardProjection(
                _wkv_shard_projection(proj, self.tp_rank, self.tp_size)
            )
        else:
            _copy_wkv_shard_scales(self._kv_shard.proj, proj, self.tp_rank)
        return True

    def _kv_projection_for(self, rows: int) -> tuple[nn.Module, bool]:
        """The projection a precomputed WKV of ``rows`` rows runs: this rank's shard while the
        peer-memory gather takes ``[rows, out / tp]``, else the replicated WKV (logged once)."""
        if self._kv_shard is None:
            return self.kv_proj, False
        shard = self._kv_shard.proj
        limit = self._ll_allgather.max_shard_words * 4
        if rows * shard.out_features * self.config.dtype.itemsize <= limit:
            return shard, True
        if not self._kv_shard_limit_logged:
            self._kv_shard_limit_logged = True
            logger.info(
                f"DeepSeek-V4.1 Engram layer {self.layer_id}: a {rows}-row WKV shard exceeds the "
                f"peer-memory gather ({limit // 1024} KB per rank); such batches project the "
                "replicated WKV"
            )
        return self.kv_proj, False

    def precompute(
        self,
        hash_indices: torch.Tensor,
        dtype: Optional[torch.dtype] = None,
        *,
        all_rank_num_tokens: list[int] | None = None,
        after: torch.cuda.Event | None = None,
    ) -> torch.Tensor | _AttentionDPEngramEmbeddings:
        """Launch the local lookup; leave its TP collective on the model stream.

        Returns this rank's flattened contribution, with ``sync_event`` marking
        completion of the lookup and optional cast. ``precompute_kv`` or
        ``forward`` recombines the shards after waiting on that event.
        Waiting here would serialize layer 0 behind both L1 and L14 lookups.
        The collective stays on the model stream because it shares communicator
        ordering and all-reduce workspaces with attention and MoE.

        Attention DP gathers token rows before lookup and retains the local span. With ``after``
        the lookup waits only for that event instead of the caller's work so far.
        """
        hash_indices, local_start, local_num_tokens, group_num_tokens = self._gather_hash_indices(
            hash_indices, all_rank_num_tokens
        )
        embeddings = self._lookup_embeddings(hash_indices, dtype, after)
        if self.enable_attention_dp:
            return _AttentionDPEngramEmbeddings(
                embeddings, local_start, local_num_tokens, group_num_tokens
            )
        return embeddings

    def _gather_hash_indices(
        self,
        hash_indices: torch.Tensor,
        all_rank_num_tokens: list[int] | None,
        *,
        allow_p2p: bool = False,
        ep2_max_tokens: int = 32768,
        channel_store: dict[tuple, object] | None = None,
        capability_verified: bool | None = None,
    ) -> tuple[torch.Tensor, int, int, tuple[int, ...]]:
        """Gather the exchange group's tokens in rank order on every table shard; also return
        this rank's offset in them and the group's per-rank token counts."""
        local_start = 0
        local_num_tokens = hash_indices.shape[0]
        group_num_tokens = ()
        if self.enable_attention_dp:
            if (
                not isinstance(all_rank_num_tokens, (list, tuple))
                or len(all_rank_num_tokens) != self.tp_size
                or any(type(count) is not int or count < 0 for count in all_rank_num_tokens)
                or all_rank_num_tokens[self.tp_rank] != local_num_tokens
            ):
                raise ValueError(
                    "Attention-DP Engram requires all_rank_num_tokens with one nonnegative "
                    "integer per TP rank, matching the local hash-row count."
                )
            # Every table shard must look up the same globally ordered token rows.
            if sum(all_rank_num_tokens):
                p2p_gathered = None
                if allow_p2p and self.tp_size == 2 and max(all_rank_num_tokens) > 2048:
                    from ..distributed.ep2_ctx_p2p import ep2_allgather_dim0_p2p

                    hash_row_bytes = int(hash_indices.shape[1]) * hash_indices.element_size()
                    hash_slot_cap = min(16 * 1024 * 1024, ep2_max_tokens * hash_row_bytes)
                    p2p_gathered = ep2_allgather_dim0_p2p(
                        hash_indices,
                        self.mapping,
                        list(all_rank_num_tokens),
                        name="engram_hash_ag",
                        max_slot_bytes=hash_slot_cap,
                        channel_store=channel_store,  # type: ignore[arg-type]
                        capability_verified=capability_verified,
                    )
                if p2p_gathered is not None:
                    hash_indices = p2p_gathered
                else:
                    hash_indices = allgather(
                        hash_indices, self.mapping, dim=0, sizes=all_rank_num_tokens
                    )
            group_start = sum(all_rank_num_tokens[: self.exchange_start])
            end = self.exchange_start + self.exchange_size
            group_num_tokens = tuple(all_rank_num_tokens[self.exchange_start : end])
            if self.exchange_size != self.tp_size and sum(all_rank_num_tokens):
                hash_indices = hash_indices.narrow(0, group_start, sum(group_num_tokens))
            local_start = sum(all_rank_num_tokens[: self.tp_rank]) - group_start
        return hash_indices, local_start, local_num_tokens, group_num_tokens

    def precompute_lookup(
        self,
        hash_indices: torch.Tensor,
        all_rank_num_tokens: list[int],
        max_ctas: int | None = None,
        allow_p2p: bool = False,
        *,
        ep2_max_tokens: int = 32768,
        channel_store: dict[tuple, object] | None = None,
        capability_verified: bool | None = None,
    ) -> _StagedEngramLookup:
        """Look up packed MXFP8 rows of every attention-DP rank's tokens on the Engram stream.

        Hash rows are gathered on the caller's stream, which orders the model's collectives.
        """
        hash_indices, _, _, group_num_tokens = self._gather_hash_indices(
            hash_indices,
            all_rank_num_tokens,
            allow_p2p=allow_p2p,
            ep2_max_tokens=ep2_max_tokens,
            channel_store=channel_store,
            capability_verified=capability_verified,
        )
        caller_stream = torch.cuda.current_stream()
        stream = self.stream
        lookup_event = self._context_lookup_event
        assert stream is not None and lookup_event is not None
        if (
            allow_p2p
            and self.tp_size == 2
            and self.exchange_size == 2
            and not torch.cuda.is_current_stream_capturing()
        ):
            from ..distributed.ep2_ctx_p2p import (
                ep2_engram_direct_lookup_launch,
                prepare_ep2_engram_direct_channel,
            )

            channel = prepare_ep2_engram_direct_channel(
                self.multi_head_embedding,
                group_num_tokens,
                self.mapping,
                max_tokens=ep2_max_tokens,
                channel_store=channel_store,  # type: ignore[arg-type]
                capability_verified=capability_verified,
            )
            if channel is not None:
                stream.wait_stream(caller_stream)
                hash_indices.record_stream(stream)
                with torch.cuda.stream(stream):
                    direct_info = ep2_engram_direct_lookup_launch(
                        self.multi_head_embedding,
                        hash_indices,
                        group_num_tokens,
                        self.mapping,
                        max_ctas,
                        max_tokens=ep2_max_tokens,
                        channel=channel,
                    )
                    if direct_info is not None:
                        lookup_event.record()
                        return _StagedEngramLookup(
                            None, group_num_tokens, direct_p2p_info=direct_info
                        )
        # Outputs come from the caller's pool, which reuses them; the Engram stream only writes.
        rows = self.multi_head_embedding.empty_packed(hash_indices.shape[0], hash_indices.device)
        stream.wait_stream(caller_stream)
        hash_indices.record_stream(stream)
        rows.record_stream(stream)
        with torch.cuda.stream(stream):
            self.multi_head_embedding.forward_packed(hash_indices, max_ctas, out=rows)
            lookup_event.record()
        return _StagedEngramLookup(rows, group_num_tokens)

    def project_lookup(self, lookup: _StagedEngramLookup) -> _PrecomputedEngramKV:
        """Send each rank its tokens' rows on the caller's stream, then project them on the
        Engram stream; ``sync_event`` marks the projection's completion."""
        caller_stream = torch.cuda.current_stream()
        stream = self.stream
        lookup_event = self._context_lookup_event
        sync_event = self.sync_event
        assert stream is not None and lookup_event is not None and sync_event is not None
        caller_stream.wait_event(lookup_event)
        direct_info = lookup.direct_p2p_info
        device = torch.device("cuda", torch.cuda.current_device())
        if direct_info is not None:
            from ..distributed.ep2_ctx_p2p import ep2_engram_direct_wait

            rows = ep2_engram_direct_wait(
                direct_info,
                device,
                auto_ack=False,
            )
        else:
            assert lookup.rows is not None
            rows = torch.ops.trtllm.alltoallv_tokens(
                lookup.rows,
                list(lookup.all_rank_num_tokens),
                self._exchange_ranks(),
                self.tp_rank - self.exchange_start,
            )
        released = False
        try:
            kv = torch.empty(
                (rows.shape[1], self.kv_proj.out_features),
                dtype=torch.bfloat16,
                device=rows.device,
            )
            stream.wait_stream(caller_stream)
            if direct_info is None:
                rows.record_stream(stream)
            kv.record_stream(stream)
            with torch.cuda.stream(stream):
                self.kv_proj.forward_packed(rows, out=kv)
                sync_event.record()
                if direct_info is not None:
                    from ..distributed.ep2_ctx_p2p import ep2_engram_direct_release

                    # Mark released before submitting so an ambiguous post-launch CUDA error
                    # cannot trigger a second release in the exception handler.
                    released = True
                    ep2_engram_direct_release(direct_info, rows.device)
            return _PrecomputedEngramKV(kv)
        except Exception:
            if direct_info is not None and not released:
                from ..distributed.ep2_ctx_p2p import ep2_engram_direct_release

                stream.wait_stream(caller_stream)
                with torch.cuda.stream(stream):
                    ep2_engram_direct_release(direct_info, device)
            raise

    def _lookup_embeddings(
        self,
        hash_indices: torch.Tensor,
        dtype: torch.dtype | None,
        after: torch.cuda.Event | None = None,
    ) -> torch.Tensor:
        if self.stream is None:
            embeddings = self.multi_head_embedding(hash_indices)
            embeddings = embeddings.flatten(start_dim=-2)
            return embeddings.to(dtype) if dtype is not None else embeddings

        # Stream waits order work; record_stream also prevents allocator reuse.
        caller_stream = torch.cuda.current_stream()
        if after is None:
            self.stream.wait_stream(caller_stream)
        else:
            self.stream.wait_event(after)
        hash_indices.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            # Leave SM capacity for concurrent model work.
            embeddings = self.multi_head_embedding(hash_indices, background=True)
            embeddings = embeddings.flatten(start_dim=-2)
            if dtype is not None:
                embeddings = embeddings.to(dtype)
            self.sync_event.record()
        embeddings.record_stream(caller_stream)
        return embeddings

    def precompute_kv(self, embeddings: torch.Tensor) -> torch.Tensor | _EngramKvShard:
        """Project local lookup results; the caller must wait on ``sync_event`` if streamed.

        With the WKV shard (``set_wkv_shard``) the result is this rank's ``_EngramKvShard``,
        which ``forward`` gathers.
        """
        if self.stream is None:
            return self.kv_proj(self._combine_embeddings(embeddings))

        caller_stream = torch.cuda.current_stream()
        caller_stream.wait_event(self.sync_event)
        # TP collectives share communicator ordering with attention and MoE.
        return self.project_combined(self._combine_embeddings(embeddings))

    def project_combined(self, embeddings: torch.Tensor) -> torch.Tensor | _EngramKvShard:
        """Launch the WKV projection of combined lookups ``[rows, H * D]`` on the Engram stream
        after the caller's work so far; ``sync_event`` marks the result (as ``precompute_kv``)."""
        caller_stream = torch.cuda.current_stream()
        stream = self.stream
        sync_event = self.sync_event
        assert stream is not None and sync_event is not None
        projection, sharded = self._kv_projection_for(embeddings.shape[0])
        stream.wait_stream(caller_stream)
        embeddings.record_stream(stream)
        with torch.cuda.stream(stream):
            kv = projection(embeddings)
            sync_event.record()
        kv.record_stream(caller_stream)
        return _EngramKvShard(kv) if sharded else kv

    def resolve_kv(
        self,
        num_tokens: int,
        embeddings: torch.Tensor
        | _AttentionDPEngramEmbeddings
        | _ExchangedEngramLookup
        | _PrecomputedEngramKV,
        *,
        precomputed_kv: torch.Tensor | _EngramKvShard | _EngramKvPairShard | None = None,
    ) -> torch.Tensor | None:
        """Resolve the WKV output tensor ``[num_tokens, (HC + 1) * D]`` without running the gate."""
        if isinstance(embeddings, _PrecomputedEngramKV):
            precomputed_kv = embeddings.kv
        if precomputed_kv is None:
            if isinstance(embeddings, (_AttentionDPEngramEmbeddings, _ExchangedEngramLookup)):
                if embeddings.local_num_tokens != num_tokens:
                    raise ValueError(
                        "Attention-DP Engram local token count does not match hidden states."
                    )
                if isinstance(embeddings, _ExchangedEngramLookup):
                    embeddings = embeddings.receive(zero_copy=True)
                else:
                    embeddings = self._local_token_embeddings(embeddings)
            else:
                if self.enable_attention_dp:
                    raise ValueError("Attention-DP Engram requires globally prefetched embeddings.")
                embeddings = self._combine_embeddings(embeddings)
            if num_tokens == 0:
                return None
            return self.kv_proj(embeddings)
        if isinstance(precomputed_kv, _EngramKvShard):
            # precompute_kv shards only what the gather takes; every rank gathers the same shape.
            assert self._ll_allgather is not None
            return self._ll_allgather.gather(precomputed_kv.shard)
        if isinstance(precomputed_kv, _EngramKvPairShard):
            return precomputed_kv.pair.take(precomputed_kv.index)
        if num_tokens == 0:
            return None
        return precomputed_kv

    def forward(
        self,
        hidden_states: torch.Tensor,
        embeddings: torch.Tensor
        | _AttentionDPEngramEmbeddings
        | _ExchangedEngramLookup
        | _PrecomputedEngramKV,
        conv_state: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        *,
        add_residual: bool = False,
        token_mask: Optional[torch.Tensor] = None,
        precomputed_kv: torch.Tensor | _EngramKvShard | _EngramKvPairShard | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Recombine lookup shards, project WKV, then run the fused FP32 gate.

        ``add_residual=True`` preserves the reference's single cast after the
        FP32 residual addition. The default returns a delta for standalone users.
        A supplied ``precomputed_kv`` must be ready on the caller's stream (a WKV shard is
        gathered here, on the caller's stream; a shard pair's first reader waits for its gather);
        the gate writes into ``out`` (which may be ``hidden_states``) when it fits.
        """
        if use_cache or conv_state is not None:
            raise ValueError(
                "DeepSeek-V4.1's Engram has no convolution, so there is no conv "
                "state to carry across decode steps."
            )
        kv = self.resolve_kv(hidden_states.shape[0], embeddings, precomputed_kv=precomputed_kv)
        if kv is None:
            return hidden_states if add_residual else torch.zeros_like(hidden_states)
        output = engram_gate(
            hidden_states,
            kv,
            self.query_norm_weight,
            self.key_norm_weight,
            self.norm_eps,
            add_residual=add_residual,
            norm_weight_product=self._gate_norm_product,
            out=out if token_mask is None else None,
        )
        if token_mask is not None:
            # Image positions receive no Engram delta.
            output = torch.where(
                token_mask[:, None, None], output, hidden_states if add_residual else 0
            )
        return output


# ---------------------------------------------------------------------------
# 2 + 3. mHC constants and the lagged-`pre` wiring
# ---------------------------------------------------------------------------


def _shared_expert_takes_fp8_1x128(mlp: nn.Module) -> bool:
    """Whether the shared expert's first projection quantizes its BF16 input with
    ``fp8_quantize_1x128_packed_ue8m0`` for DeepGEMM, so it can take those bytes prequantized."""
    from tensorrt_llm._utils import is_sm_100f

    from ..custom_ops.torch_custom_ops import _USE_FUSED_FP8_QUANT_PACK
    from ..modules.linear import FP8BlockScalesLinearMethod

    shared = getattr(mlp, "shared_experts", None)
    proj = getattr(shared, "gate_up_proj", None)
    return (
        proj is not None
        and not getattr(shared, "split_gate_up", False)
        and isinstance(proj.quant_method, FP8BlockScalesLinearMethod)
        and _USE_FUSED_FP8_QUANT_PACK
        and is_sm_100f()
        and not proj.use_cute_dsl_blockscaling_mm
        and not proj.disable_deep_gemm
    )


def _replica_moe_input(
    x: torch.Tensor | Fp4QuantizedTensor, rows: slice
) -> torch.Tensor | Fp4QuantizedTensor:
    """Slice all views of the split boundary output with the same row ownership."""
    if not isinstance(x, Fp4QuantizedTensor):
        return x[rows]
    bf16 = x.unquantized_hidden_states
    if (
        x.is_sf_swizzled
        or bf16 is None
        or x.reciprocal_scale is not None
        or x.fp8_1x128 is not None
    ):
        raise ValueError("The replica FFN requires linear NVFP4 scales and BF16 router rows")
    return Fp4QuantizedTensor(
        x.fp4_tensor[rows],
        x.scaling_factor.view(6, -1)[rows].reshape(-1),
        is_sf_swizzled=False,
        unquantized_hidden_states=bf16[rows],
    )


class DeepseekV41DecoderLayer(DeepseekV4DecoderLayer):
    """V4 decoder scaffolding with CSA2 attention and lagged mHC coefficients.

    Each sublayer consumes the previous ``pre`` and carries its own in
    ``HCState.pre_mix``. Lagged fused boundaries include RMSNorm and absorb
    deferred post updates when the next layer does not need the residual first.
    """

    attention_cls = DeepseekV41Attention
    _v41_next_engram = False
    _replica_workspace: ReplicaLamportWorkspace | None = None

    def _make_mhc(self) -> mHC:
        """Use hc_eps for sigmoid/Sinkhorn and rms_norm_eps for mixer statistics.

        V4.1 uses 1e-6 and 1e-20 respectively; the mHC module defaults differ.
        """
        config = self.config
        hc_eps = config.hc_eps
        return mHC(
            config.hc_mult,
            config.hidden_size,
            config.hc_sinkhorn_iters,
            dtype=torch.float32,
            eps=hc_eps,
            norm_eps=config.rms_norm_eps,
            sinkhorn_eps=hc_eps,
            post_mult_value=2.0,
            single_pass_boundary=True,
        )

    def _make_engram(self, layer_idx: int, engram_config, vocab_sizes_flat, stream):
        pretrained = self.model_config.pretrained_config
        checkpoint_dir = pretrained.name_or_path
        share_key = _engram_table_share_key(checkpoint_dir, layer_idx)
        # The checkpoint loader reads the same quantization_config to check the table's layout.
        text = getattr(pretrained, "text_config", pretrained)
        quantization_config = getattr(text, "quantization_config", None)
        runtime = self.model_config.extra_attrs.get("engram_config")
        fabric = runtime.fabric_sharing if runtime is not None else None
        if fabric is not None:
            role = normalize_disagg_role(os.environ.get("TRTLLM_DISAGG_ROLE"))
            fabric = fabric.for_server(role)
        return DeepseekV41Engram(
            layer_id=layer_idx,
            config=engram_config,
            vocab_sizes_flat=vocab_sizes_flat,
            stream=stream,
            mapping=self.mapping,
            allreduce_strategy=self.model_config.allreduce_strategy,
            table_share_key=share_key,
            fabric_config=fabric,
            table_mxfp4=engram_table_is_mxfp4(quantization_config, layer_idx),
        )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Attention completes TP reduction before mHC; do not reduce the FFN input again.
        self.fusion_config.PRE_MOE_FUSION = False
        self.disable_attn_allreduce = not self.self_attn.reduce_output
        # Override even environment-enabled V4 fusion: it cannot consume lagged pre.
        self.enable_fused_hc = False
        # Attention TP without attention DP: every rank computes this layer's residual stream, so
        # its mHC boundaries must give the same bits on every rank.
        replicated = self.mapping.tp_size > 1 and not self.mapping.enable_attention_dp
        self.hc_attn.replicated = replicated
        self.hc_ffn.replicated = replicated
        self.defer_post_mapping = False
        # V4.1's own cross-layer deferral: hand hc_ffn.post_mapping to the next layer,
        # whose fused lagged entry (mHC.fused_hc_lagged) absorbs it. Set by
        # DeepseekV41ForCausalLM.post_load_weights once the neighbours are known.
        self._v41_defer_post_mapping = False
        # Whether the immediate consumer of this layer's deferred MoE output can fold a
        # lossless MoeCombinePlane / MoeSharedAdd directly into its split boundary.
        self._v41_next_consumes_folded_moe = False
        self._v41_is_last_layer = False
        # Whether the FFN boundary also writes the NVFP4 input of the routed experts; set by
        # DeepseekV41ForCausalLM.post_load_weights once the MoE backend is built.
        self._moe_nvfp4_input = False
        # Whether that boundary also writes the shared expert's FP8 1x128 input (same pass).
        self._shared_fp8_1x128 = False
        # Split boundaries (mHC.split_hc_lagged): coefficients on their own stream.
        aux_stream_dict = args[2] if len(args) > 2 else kwargs.get("aux_stream_dict")
        self._mhc_coeff_stream = (aux_stream_dict or {}).get(AuxStreamType.MhcCoefficients)
        self._mhc_attn_events = (torch.cuda.Event(), torch.cuda.Event())
        self._mhc_ffn_events = (torch.cuda.Event(), torch.cuda.Event())
        # Split boundaries that all-reduce the sublayer output themselves (resolved lazily).
        self._mhc_lamport = None
        self._mhc_lamport_resolved = False

    def _engram_live_rows(
        self, residual: torch.Tensor, live: PassRows, image_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Engram of an encoder-pass graph, in an eager break: mixes the forward's lookup into the
        live rows of the padded residual in place; padding rows keep their value."""
        layer_idx = self.layer_idx

        def apply(states: torch.Tensor) -> None:
            rows = live.rows
            if rows > states.shape[0]:
                raise ValueError("Engram rows exceed the padded pass input")
            if live.engram is None and live.launch_engram is None:
                return
            with live.live_counts():
                if live.launch_engram is not None:
                    # Collective lookup launch must run on every rank, including rows == 0.
                    live.launch_engram(layer_idx)
                if live.engram is None or layer_idx not in live.engram:
                    return
                event = live.engram_events.get(layer_idx)
                if event is not None:
                    event.wait(torch.cuda.current_stream())
                if not rows:
                    # Still join any collective inside resolve_kv (e.g. alltoallv_tokens).
                    if self.engram is not None:
                        self.engram.resolve_kv(0, live.engram[layer_idx])
                    return
                target = states[:rows]
                result = self.engram(
                    target,
                    live.engram[layer_idx],
                    add_residual=True,
                    **({"token_mask": ~image_mask[:rows]} if image_mask is not None else {}),
                    out=target,
                )
            if result.data_ptr() != target.data_ptr():
                target.copy_(result)

        eager_on_graph(apply)(residual)
        return residual

    def _can_skip_attn_bf16(self, attn_metadata, kwargs: dict) -> bool:
        """Whether SWA/REUSE attention consumes only ``hidden_states_mxfp8`` (safe to omit BF16)."""
        return (
            getattr(attn_metadata, "num_ctx_tokens", None) == 0
            and kwargs.get("row_split") is None
            and kwargs.get("live_rows") is None
            and not is_in_breakable_cuda_graph()
            and self.self_attn.layer.mode in (CSA2Mode.SWA, CSA2Mode.REUSE)
        )

    def _mhc_split(
        self,
        num_tokens: int,
        post_update: bool = True,
        coefficients: bool = True,
        ffn: bool = False,
    ) -> bool:
        """Split a boundary of this layer: decode-sized rows under CUDA-graph multi-stream.

        The critical half then runs in one launch and the coefficients overlap the sublayer on
        the coefficient stream; without multi-stream they would serialize, and the fused
        boundary is faster. Attention entries with a post update keep ``mega_mhc`` from 1024 rows
        (see ``split_max_tokens``): their coefficient kernel would hold SMs the query projection
        needs. Above ``LOWM_MAX_TOKENS`` rows the coefficients need the CuTe DSL coefficient
        kernel of the boundary's module; above ``MMA_SYNC_MAX_TOKENS`` rows the boundary must not
        all-reduce the sublayer output itself.
        """
        return (
            self._mhc_coeff_stream is not None
            and do_multi_stream()
            and mhc_split_enabled(
                num_tokens,
                self.hidden_size,
                self.hc_attn.mult,
                post_update and coefficients and not ffn,
            )
            and (
                not coefficients
                or num_tokens <= LOWM_MAX_TOKENS
                or (self.hc_ffn if ffn else self.hc_attn).coefficient_kernel_ready(num_tokens)
            )
            and (num_tokens <= MMA_SYNC_MAX_TOKENS or self._mhc_fused_allreduce() is None)
        )

    def _capture_pass_rows(self, residual: torch.Tensor, live: PassRows) -> None:
        """Capture live decoder rows into this forward's speculative buffer."""

        def capture(states: torch.Tensor) -> None:
            metadata = live.spec_metadata
            if not live.rows or metadata is None:
                return
            metadata.maybe_capture_hidden_states(
                self.layer_idx,
                states[: live.rows].reshape(live.rows, -1),
                row_indices=live.attn_metadata.csa2_replay_query_rows,
            )

        eager_on_graph(capture)(residual)

    def _mhc_fused_allreduce(self):
        """Workspace for split boundaries that all-reduce the sublayer output in their own launch.

        Not under breakable CUDA graphs, whose attention path always reduces its output.
        """
        if is_in_breakable_cuda_graph():
            return None
        if not self._mhc_lamport_resolved:
            self._mhc_lamport = mhc_lamport_allreduce(
                self.mapping, self.model_config.allreduce_strategy
            )
            self._mhc_lamport_resolved = True
        return self._mhc_lamport

    def _ob_weights(self) -> tuple:
        """The MXFP8 o_b projection's weight and swizzled scales, as the attention's GEMM reads them."""
        linear = self.self_attn.o_b_proj
        if linear.weight.dtype != torch.float8_e4m3fn:
            return ()
        return tuple(
            t
            # Before projection dispatch only the weight is shared by both paths.
            for t in (
                (linear.weight,)
                if self._replica_workspace is not None
                else (linear.weight, linear.weight_scale)
            )
            if t.is_contiguous() and t.data_ptr() % 16 == 0 and t.nbytes % 16 == 0
        )

    def _moe_supports_unfinalized(self) -> bool:
        """Whether the routed experts can hand back their rows before the top-k combine."""
        experts = self.mlp.experts
        return getattr(experts, "backend", experts).supports_unfinalized_output()

    def _decoder_global_input(self, hc_state: HCState) -> torch.Tensor:
        """Use the ordinary fused boundary's collapse/norm and BF16 rounding."""
        if hc_state.is_deferred or hc_state.pre_mix is None:
            raise ValueError("Decoder global production requires resolved encoder states")
        # The fused boundary also computes coefficients. Only its normalized
        # input is needed for Global production; reusing it preserves the same
        # arithmetic as ordinary prefill without restoring the retired kernels.
        _, _, _, layer_input = self.hc_attn.pre_mapping_lagged(
            hc_state.residual,
            hc_state.pre_mix,
            norm_weight=self.input_layernorm.weight,
            norm_eps=self.input_layernorm.variance_epsilon,
        )
        return layer_input

    def forward(
        self,
        position_ids: torch.IntTensor,
        hc_state: HCState,
        attn_metadata,
        spec_metadata: Optional[SpecMetadata] = None,
        input_ids: Optional[torch.IntTensor] = None,
        engram_embeddings=None,
        image_mask: Optional[torch.Tensor] = None,
        precomputed_engram_kv: torch.Tensor | None = None,
        after_attention_callback: Callable[[], None] | None = None,
        unrouted_rows: torch.Tensor | None = None,
        capture_rows: PassRows | None = None,
        **kwargs,
    ) -> HCState:
        """Run Engram, attention and MoE with lagged mHC coefficients.

        Compute coefficients from the uncollapsed residual, collapse with the
        incoming pre, then apply the sublayer and post update to that same residual.
        Carry the FFN's pre to the next block in the returned HCState. The MoE may skip the
        filler rows ``unrouted_rows`` marks.
        """
        hc_state.wait_coefficients()
        residual = hc_state.residual
        pre_mix = hc_state.pre_mix

        if residual.shape[0] == 0:
            if after_attention_callback is not None:
                after_attention_callback()
            # An ADP peer still participates in each MoE collective when other
            # ranks have Decoder queries. Local attention and mHC have no rows.
            if self.mapping.enable_attention_dp and any(attn_metadata.all_rank_num_tokens or ()):
                self.forward_MoE(
                    hidden_states=residual[:, 0, :],
                    attn_metadata=attn_metadata,
                    spec_metadata=spec_metadata,
                    input_ids=input_ids,
                    hidden_states_normalized=True,
                    **({"image_mask": image_mask} if image_mask is not None else {}),
                )
            return HCState.resolved(residual, pre_mix=pre_mix)

        capture_this_layer = spec_metadata is not None and spec_metadata.is_layer_capture(
            self.layer_idx
        )
        dspark_capture = capture_this_layer and spec_metadata.spec_dec_mode.is_dspark()
        deferred = hc_state.is_deferred
        num_rows = residual.shape[0]
        ffn_split = self._mhc_split(num_rows, ffn=True)
        attn_coeff_event = None
        layer_input_mxfp8 = None
        skip_bf16 = False

        # SM103 fused 1-ahead L2-prefetch EngramGate + mHC Collapse + RMSNorm
        # (+ optional deferred mhcPost, + optional MXFP8, + dynamic live-row prefix during replay).
        if (
            self.engram is not None
            and engram_embeddings is not None
            and pre_mix is not None
            and engram_functional.engram_sm103_supported()
            and not (capture_this_layer and not dspark_capture)
            and self.hidden_size == 5120
            and self.hc_attn.mult == 4
            and residual.dtype == torch.bfloat16
            and hc_state.x_prev_allreduce is None
        ):
            dev = residual.device
            res_in = _align16_contiguous(residual.reshape(num_rows, 4, 5120))
            # Always use a distinct output buffer so __restrict__ hiddenIn/residualOut never alias.
            res_cur = torch.empty_like(res_in)
            pre_in = pre_mix.reshape(num_rows, 4).to(torch.float32).contiguous()
            nw = _align16_contiguous(self.input_layernorm.weight.to(torch.bfloat16))
            norm_eps = self.input_layernorm.variance_epsilon
            engram_eps = self.engram.norm_eps
            gnp = self.engram._gate_norm_product
            if gnp is None:
                gnp = (
                    self.engram.query_norm_weight.float() * self.engram.key_norm_weight.float()
                ).contiguous()
            else:
                gnp = _align16_contiguous(gnp)
            fp4_args = None
            if deferred:
                fold = hc_state.x_prev
                if (
                    isinstance(fold, MoeCombinePlane)
                    and engram_embeddings is not _LIVE_ENGRAM
                    and num_rows >= _ENGRAM_FP4_MIN_ROWS
                ):
                    fp4_args = fold.engram_fp4_inputs(num_rows)
                reduced_x = (
                    fold.shared
                    if fp4_args is not None and isinstance(fold, MoeCombinePlane)
                    else hc_state.reduced_x_prev()
                )
                assert (
                    reduced_x is not None
                    and hc_state.post_mix is not None
                    and hc_state.comb_mix is not None
                )
                x_prev_in = _align16_contiguous(reduced_x)
                pm_in = hc_state.post_mix.reshape(num_rows, 4).to(torch.float32).contiguous()
                cm_in = hc_state.comb_mix.reshape(num_rows, 16).to(torch.float32).contiguous()
            else:
                x_prev_in = pm_in = cm_in = None
            is_live_graph = engram_embeddings is _LIVE_ENGRAM
            mxfp8 = (
                not is_live_graph
                and kwargs.get("live_rows") is None
                and not is_in_breakable_cuda_graph()
                and self.self_attn.takes_mxfp8_input_for(num_rows)
            )
            skip_bf16 = mxfp8 and self._can_skip_attn_bf16(attn_metadata, kwargs)
            y_bf16 = (
                None
                if skip_bf16
                else torch.empty((num_rows, 5120), dtype=torch.bfloat16, device=dev)
            )
            y_fp8 = y_sf = None
            if mxfp8:
                padded_m = ((num_rows + 127) // 128) * 128
                y_fp8 = torch.empty((num_rows, 5120), dtype=torch.float8_e4m3fn, device=dev)
                y_sf = torch.empty(padded_m * 160, dtype=torch.uint8, device=dev)

            if is_live_graph:
                live = kwargs["live_rows"]
                layer_idx = self.layer_idx
                engram_mod = self.engram

                def _apply_fused_engram(
                    xp: torch.Tensor | None,
                    rp: torch.Tensor,
                    pmp: torch.Tensor | None,
                    cmp: torch.Tensor | None,
                    prep: torch.Tensor,
                    rc: torch.Tensor,
                    yb: torch.Tensor | None,
                    imask: torch.Tensor | None,
                ) -> None:
                    rows = live.rows
                    if rows > rp.shape[0]:
                        raise ValueError("Engram rows exceed the padded pass input")
                    kv = None
                    if live.engram is not None or live.launch_engram is not None:
                        with live.live_counts():
                            if live.launch_engram is not None:
                                # Collective lookup launch must run on every rank, even if rows == 0.
                                live.launch_engram(layer_idx)
                            if live.engram is not None and layer_idx in live.engram:
                                event = live.engram_events.get(layer_idx)
                                if event is not None:
                                    event.wait(torch.cuda.current_stream())
                                kv = engram_mod.resolve_kv(rows, live.engram[layer_idx])
                    tmask = (
                        (~imask[:rows]).view(torch.uint8).contiguous()
                        if (imask is not None and rows > 0)
                        else None
                    )
                    torch.ops.trtllm.engram_fused_gate_collapse_norm(
                        xp,
                        rp,
                        pmp,
                        cmp,
                        _align16_contiguous(kv) if kv is not None else None,
                        gnp,
                        prep,
                        nw,
                        rc,
                        yb,
                        None,
                        None,
                        tmask,
                        engram_eps,
                        norm_eps,
                        int(rows),
                    )

                eager_on_graph(_apply_fused_engram)(
                    x_prev_in, res_in, pm_in, cm_in, pre_in, res_cur, y_bf16, image_mask
                )
            else:
                kv = self.engram.resolve_kv(
                    num_rows, engram_embeddings, precomputed_kv=precomputed_engram_kv
                )
                tmask = (
                    (~image_mask).view(torch.uint8).contiguous() if image_mask is not None else None
                )
                torch.ops.trtllm.engram_fused_gate_collapse_norm(
                    x_prev_in,
                    res_in,
                    pm_in,
                    cm_in,
                    _align16_contiguous(kv) if kv is not None else None,
                    gnp,
                    pre_in,
                    nw,
                    res_cur,
                    y_bf16,
                    y_fp8,
                    y_sf,
                    tmask,
                    engram_eps,
                    norm_eps,
                    int(num_rows),
                    *(fp4_args or ()),
                )

            use_split = self._mhc_split(num_rows, post_update=False)
            lamport = self._mhc_fused_allreduce() if use_split else None
            if use_split and self._mhc_coeff_stream is not None:
                fork, done = self._mhc_attn_events
                fork.record()
                with torch.cuda.stream(self._mhc_coeff_stream):
                    fork.wait()
                    attn_pre, post_mix, comb_mix = self.hc_attn.lagged_coefficients(
                        res_cur, release_after_wait=ffn_split
                    )
                    done.record()
                attn_coeff_event = done
            else:
                attn_pre, post_mix, comb_mix = self.hc_attn.lagged_coefficients(
                    res_cur, release_after_wait=ffn_split
                )
            residual = res_cur
            layer_input = res_cur[:, 0, :] if y_bf16 is None else y_bf16
            if mxfp8:
                layer_input_mxfp8 = MxFp8QuantizedTensor(y_fp8, y_sf, is_sf_swizzled=True)
        else:
            # Engram and non-DSpark capture need the residual before the fused entry. DSpark captures
            # the fused entry's residual, which is the post update bit for bit.
            needs_resolved = (self.engram is not None and engram_embeddings is not None) or (
                capture_this_layer and not dspark_capture
            )
            if deferred and needs_resolved:
                allreduce = (
                    self._mhc_fused_allreduce() if hc_state.x_prev_allreduce is not None else None
                )
                if allreduce is not None:
                    # All-reduce and post-map the previous MoE partial in one boundary launch; its
                    # collapse output is not used.
                    residual, _ = mhc_allreduce_post_collapse_norm(
                        hc_state.x_prev,
                        residual,
                        hc_state.post_mix,
                        hc_state.comb_mix,
                        pre_mix,
                        self.input_layernorm.weight,
                        self.input_layernorm.variance_epsilon,
                        allreduce,
                    )
                else:
                    residual = self.hc_attn.post_mapping(
                        x=hc_state.reduced_x_prev(),
                        residual=residual,
                        post_layer_mix=hc_state.post_mix,
                        comb_res_mix=hc_state.comb_mix,
                    )
                deferred = False

            # Engram updates both the mHC coefficient input and post-update residual.
            if self.engram is not None and engram_embeddings is _LIVE_ENGRAM:
                residual = self._engram_live_rows(residual, kwargs["live_rows"], image_mask)
            elif self.engram is not None and engram_embeddings is not None:
                residual = self.engram(
                    residual,
                    engram_embeddings,
                    add_residual=True,
                    **({"token_mask": ~image_mask} if image_mask is not None else {}),
                    precomputed_kv=precomputed_engram_kv,
                )

            # --- attention sublayer -------------------------------------------
            # Fused boundary: lagged pre-mix with the input RMSNorm folded in
            # (mHC.fused_hc_lagged / pre_mapping_lagged). Decode-sized rows under multi-stream split
            # it: post update + collapse + RMSNorm in one launch, the coefficients on the coefficient
            # stream until the next boundary (mHC.split_hc_lagged).
            split = self._mhc_split(residual.shape[0], post_update=deferred)
            ffn_split = self._mhc_split(residual.shape[0], ffn=True)
            # Split boundaries can also all-reduce the sublayer output in their own launch.
            lamport = self._mhc_fused_allreduce() if split else None
            # The entry boundary (split or single-pass) also emits the MXFP8 input of the fused
            # query/SWA projection.
            if split:
                entry_allreduce = None
                x_prev = None
                if deferred:
                    if lamport is not None and hc_state.x_prev_allreduce is not None:
                        x_prev, entry_allreduce = hc_state.x_prev, lamport
                    elif (
                        isinstance(hc_state.x_prev, (MoeCombinePlane, MoeSharedAdd))
                        and hc_state.x_prev_allreduce is None
                    ):
                        x_prev = hc_state.x_prev
                    else:
                        x_prev = hc_state.reduced_x_prev()
                mxfp8 = self.self_attn.takes_mxfp8_input_for(residual.shape[0])
                skip_bf16 = mxfp8 and self._can_skip_attn_bf16(attn_metadata, kwargs)
                boundary = self.hc_attn.split_hc_lagged(
                    x_prev,
                    residual,
                    hc_state.post_mix if deferred else None,
                    hc_state.comb_mix if deferred else None,
                    pre_mix,
                    self.input_layernorm.weight,
                    self.input_layernorm.variance_epsilon,
                    coeff_stream=self._mhc_coeff_stream,
                    events=self._mhc_attn_events,
                    allreduce=entry_allreduce,
                    mxfp8=mxfp8,
                    skip_bf16=skip_bf16,
                    allow_rms_reorder=True,
                    # The split FFN boundary reads these coefficients after its dependency wait.
                    coefficients_release_after_wait=ffn_split,
                    # The attention's o_b projection then reads its weights from L2.
                    l2_prefetch=self._ob_weights() if entry_allreduce is not None else (),
                )
                residual, attn_pre, post_mix, comb_mix, layer_input, attn_coeff_event = boundary[:6]
                if mxfp8:
                    layer_input_mxfp8 = MxFp8QuantizedTensor(*boundary[6], is_sf_swizzled=True)
                del boundary
            elif deferred:
                # Previous layer's post update + this boundary in one fused pair; `residual`
                # becomes the materialized stream that this layer's post_mapping needs.
                mxfp8 = self.self_attn.takes_mxfp8_input_for(residual.shape[0])
                skip_bf16 = mxfp8 and self._can_skip_attn_bf16(attn_metadata, kwargs)
                # The context indexer and compressor can still read the normalized BF16 rows.
                prefill_mxfp8 = (
                    not mxfp8
                    and attn_metadata.num_ctx_tokens == residual.shape[0]
                    and kwargs.get("row_split") is None
                    and kwargs.get("live_rows") is None
                    and not is_in_breakable_cuda_graph()
                    and self.self_attn.takes_mxfp8_prefill_input(residual)
                )
                mxfp8 = mxfp8 or prefill_mxfp8
                boundary = self.hc_attn.fused_hc_lagged(
                    hc_state.reduced_x_prev(),
                    residual,
                    hc_state.post_mix,
                    hc_state.comb_mix,
                    pre_mix,
                    norm_weight=self.input_layernorm.weight,
                    norm_eps=self.input_layernorm.variance_epsilon,
                    mxfp8=mxfp8,
                    skip_bf16=skip_bf16,
                    sinkhorn_stream=self._mhc_coeff_stream,
                    return_coeff_event=True,
                )
                residual, attn_pre, post_mix, comb_mix, layer_input = boundary[:5]
                attn_coeff_event = boundary[-1]
                if mxfp8 and boundary[5] is not None:
                    if prefill_mxfp8:
                        layer_input_mxfp8 = MhcPrefillInput(boundary[5])
                    else:
                        layer_input_mxfp8 = MxFp8QuantizedTensor(*boundary[5], is_sf_swizzled=True)
                del boundary
            else:
                boundary = self.hc_attn.pre_mapping_lagged(
                    residual,
                    pre_mix,
                    norm_weight=self.input_layernorm.weight,
                    norm_eps=self.input_layernorm.variance_epsilon,
                    sinkhorn_stream=self._mhc_coeff_stream,
                    return_coeff_event=True,
                )
                attn_pre, post_mix, comb_mix, layer_input, attn_coeff_event = boundary
                del boundary
        if skip_bf16:
            assert attn_metadata.num_ctx_tokens == 0, (
                "skip_bf16 passes a stale BF16 layer_input and is only safe when "
                "attn_metadata.num_ctx_tokens == 0"
            )
        capture_done = None
        if capture_rows is not None:
            self._capture_pass_rows(residual, capture_rows)
        elif dspark_capture:
            # Capture the post-Engram entry state, not V4's post-MoE state, beside the attention.
            # DSpark averages the mult axis of the flat [N, mult * hidden] stream.
            capture_done = cast("DSparkSpecMetadata", spec_metadata).capture_on_side_stream(
                self.layer_idx,
                residual.reshape(residual.shape[0], -1),
                getattr(attn_metadata, "csa2_replay_query_rows", None),
            )
        replica_step = (
            self._replica_workspace is not None
            and ffn_split
            and lamport is not None
            and num_rows == 6
            and attn_metadata.num_contexts == 0
            and attn_metadata.num_seqs == 1
            and getattr(attn_metadata, "csa2_replay_mode", None) is None
            and capture_rows is None
            and kwargs.get("live_rows") is None
            and kwargs.get("row_split") is None
        )
        defer_ob = replica_step and attn_coeff_event is not None and self._moe_nvfp4_input
        streamk_mhc = (
            Csa2ObMhc(
                self.post_attention_layernorm.variance_epsilon,
                residual_after_wait=attn_coeff_event is None,
                nvfp4=self._moe_nvfp4_input,
                defer_lowm=defer_ob,
            )
            if defer_ob or (ffn_split and lamport is None and residual.shape[0] == 64)
            else None
        )
        x_attn = self.self_attn(
            position_ids=position_ids,
            hidden_states=layer_input,
            attn_metadata=attn_metadata,
            hidden_states_mxfp8=layer_input_mxfp8,
            streamk_mhc=streamk_mhc,
            # The split FFN boundary loads its constant inputs, and after a split entry also
            # its residual, before its PDL wait, so the all-reduce may release it once its own
            # wait returns.
            all_reduce_params=AllReduceParams(
                enable_allreduce=not self.disable_attn_allreduce and lamport is None,
                trigger_completion_at_end=not ffn_split,
            ),
            **kwargs,
        )
        # Release the entry activations before allocating the FFN workspace.
        del layer_input_mxfp8, layer_input
        if after_attention_callback is not None:
            after_attention_callback()
        if capture_done is not None:
            torch.cuda.current_stream().wait_event(capture_done)
        # Attention's post update + FFN boundary + post_attention RMSNorm in one fused pair.
        ffn_coeff_event = None
        nvfp4_scale = (
            self.mlp.experts.backend.fc31_input_scale.view(1) if self._moe_nvfp4_input else None
        )
        if attn_coeff_event is not None:
            torch.cuda.current_stream().wait_event(attn_coeff_event)
        if ffn_split:
            residual, ffn_pre, post_mix, comb_mix, layer_input, ffn_coeff_event = (
                self.hc_ffn.split_hc_lagged(
                    x_attn,
                    residual,
                    post_mix,
                    comb_mix,
                    attn_pre,
                    self.post_attention_layernorm.weight,
                    self.post_attention_layernorm.variance_epsilon,
                    coeff_stream=self._mhc_coeff_stream,
                    events=self._mhc_ffn_events,
                    allreduce=lamport,
                    nvfp4_scale=nvfp4_scale,
                    residual_after_wait=attn_coeff_event is None,
                )
            )
        else:
            boundary = self.hc_ffn.fused_hc_lagged(
                x_attn,
                residual,
                post_mix,
                comb_mix,
                attn_pre,
                norm_weight=self.post_attention_layernorm.weight,
                norm_eps=self.post_attention_layernorm.variance_epsilon,
                nvfp4_scale=nvfp4_scale,
                fp8_1x128=self._shared_fp8_1x128,
                sinkhorn_stream=self._mhc_coeff_stream,
                return_coeff_event=True,
            )
            residual, ffn_pre, post_mix, comb_mix, layer_input, ffn_coeff_event = boundary
        # The next layer's split entry loads its residual before its PDL wait, or all-reduces the
        # MoE output itself.
        trigger_allreduce_at_end = not (
            self._mhc_split(residual.shape[0]) and self._v41_defer_post_mapping
        )
        moe_allreduce = getattr(self.mlp, "allreduce", None)
        moe_partial = (
            lamport is not None and self._v41_defer_post_mapping and moe_allreduce is not None
        )
        # The next boundary can also combine the un-finalized expert rows, unless the next layer
        # materializes its residual first (a capture layer; a DSpark one captures the fused entry's
        # residual instead).
        materializes_next = (
            spec_metadata is not None
            and spec_metadata.is_layer_capture(self.layer_idx + 1)
            and not spec_metadata.spec_dec_mode.is_dspark()
        )
        moe_unfinalized = moe_partial and self._moe_supports_unfinalized() and not materializes_next
        final_close_blocked = (
            self._v41_is_last_layer
            and spec_metadata is not None
            and spec_metadata.is_layer_capture(-1)
        )
        defer_moe_fold = (
            self._v41_defer_post_mapping
            and self._v41_next_consumes_folded_moe
            and moe_allreduce is None
            and not moe_partial
            and not materializes_next
            and not final_close_blocked
            and self._mhc_split(residual.shape[0])
        )
        fold_engram = (
            self._v41_next_engram
            and residual.shape[0] >= _ENGRAM_FP4_MIN_ROWS
            and attn_metadata.num_ctx_tokens > 0
            and moe_allreduce is None
            and not materializes_next
            and kwargs.get("live_rows") is None
            and not is_in_breakable_cuda_graph()
            and engram_functional.engram_sm103_supported()
        )
        # The final close consumes a full TP partial. All other decode boundaries
        # can exchange two complete rows per replica while keeping the residual full.
        workspace = (
            self._replica_workspace
            if replica_step and moe_unfinalized and not self._v41_is_last_layer
            else None
        )
        if workspace is not None:
            rows = workspace.rows
            layer_input = _replica_moe_input(layer_input, rows)
            if input_ids is not None:
                input_ids = input_ids[rows]
            if image_mask is not None:
                image_mask = image_mask[rows]
            if unrouted_rows is not None:
                unrouted_rows = unrouted_rows[rows]
        x_ffn = self.forward_MoE(
            hidden_states=layer_input,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            input_ids=input_ids,
            hidden_states_normalized=True,
            unrouted_rows=unrouted_rows,
            skip_allreduce=moe_partial,
            trigger_allreduce_at_end=trigger_allreduce_at_end,
            unfinalized=moe_unfinalized,
            defer_moe_fold="engram_fp4" if fold_engram else defer_moe_fold,
            **({"image_mask": image_mask} if image_mask is not None else {}),
        )
        if moe_unfinalized:
            shared_out, fc2_out, expert_scales, permuted_idx = x_ffn
            x_ffn = MoeUnfinalized(
                shared=shared_out,
                fc2=fc2_out,
                scales=expert_scales.view(shared_out.shape[0], -1),
                perm=permuted_idx.view(shared_out.shape[0], -1),
                replica_workspace=workspace,
            )
        if self._v41_defer_post_mapping:
            # Defer hc_ffn.post_mapping into the next layer's fused entry boundary; the
            # next layer materializes it itself if it cannot absorb it (see forward entry).
            return HCState.deferred(
                residual,
                post_mix,
                comb_mix,
                x_ffn,
                pre_mix=ffn_pre,
                coeff_event=ffn_coeff_event,
                x_prev_allreduce=(
                    (lambda parts: moe_allreduce(parts.finalize()))
                    if moe_unfinalized
                    else moe_allreduce
                    if moe_partial
                    else None
                ),
            )
        if ffn_coeff_event is not None:
            torch.cuda.current_stream().wait_event(ffn_coeff_event)
        residual = self.hc_ffn.post_mapping(
            x=x_ffn,
            residual=residual,
            post_layer_mix=post_mix,
            comb_res_mix=comb_mix,
        )

        # `ffn_pre` rides to the next block, which collapses with it.
        return HCState.resolved(residual, pre_mix=ffn_pre)


# ---------------------------------------------------------------------------
# 4. No hc_head: the stream is opened and closed differently
# ---------------------------------------------------------------------------


class DeepseekV41Model(DeepseekV4Model):
    """V4's model body with V4.1's two mHC stream boundaries.

    The shared loop retains Engram lookup, event waits and PP handling. V4.1
    overrides the stream boundaries and schedules eligible Engram projections.
    """

    decoder_layer_cls = DeepseekV41DecoderLayer
    uses_hc_head = False
    splits_mhc_boundaries = True
    _mhc_graph_rows = 0
    # Whether this forward may / did close the stream with the fused boundary.
    _final_close_allowed = False
    _final_close_fused = False
    # The Engram peer-memory exchange (set after weight loading), the Engram
    # layers it serves in exchange order, the forward's hash rows and its exchanged round.
    _engram_adp_exchange = None
    _engram_exchange_layers: tuple[int, ...] = ()
    _engram_forward_hashes: dict | None = None
    _engram_adp_round = None
    # Class default so a model built without __init__ (unit-test stubs) has no Engram.
    use_engram = False
    # Models built without __init__ (test stubs) run both bounded-replay passes eagerly.
    _decoder_pass_graph: DecoderPassGraph | None = None
    _encoder_pass_graph: EncoderPassGraph | None = None
    _pass_capture_layer_ids: frozenset[int] = frozenset()
    # This forward's Engram context-overlap decision, taken at its entry.
    _engram_overlap_decision: bool | None = None
    # Models built without __init__ (test stubs) do not overlap the Engram context work.
    _engram_context_overlap = False
    _engram_ep2_p2p_ready = False
    _engram_ep2_p2p_active: bool | None = None
    _engram_ep2_p2p_checked_kv_impl: object = None
    _engram_ep2_p2p_zero_quota_probes = 0
    _engram_ep2_p2p_max_tokens: int = 32768
    _ep2_p2p_channels: dict[tuple, object] | None = None
    _pending_direct_p2p_lookups: list[tuple[DeepseekV41Engram, _StagedEngramLookup]] | None = None
    _engram_projection_layers: dict[int, int] = {}
    _engram_wkv_gather_event: torch.cuda.Event | None = None
    _engram_pair_on_consumer = False
    # A captured decode step's mark (``mark_prologue_start``); its Engram lookups and the
    # ``_PrologueFork`` on ``_prologue_stream`` wait only for it.
    _prologue_event: torch.cuda.Event | None = None
    _prologue_pending = False
    _prologue_start: torch.cuda.Event | None = None
    _prologue_stream: torch.cuda.Stream | None = None

    def __init__(self, model_config: ModelConfig[PretrainedConfig], *args, **kwargs):
        # Its NVFP4 MoEs run the FC2 of small un-finalized calls as the CuTe DSL kernel and route decode
        # steps in one cluster.
        mapping = model_config.mapping
        sm107_moe = (
            mapping.tp_size == 8
            and mapping.moe_tp_size == 4
            and mapping.moe_ep_size == 2
            and not mapping.enable_attention_dp
        )
        model_config.extra_attrs[MOE_DECODE_OPTIONS] = replace(
            MoEDecodeOptions.of(model_config.extra_attrs),
            cute_fc2_rows=0 if get_sm_version() == 107 and not sm107_moe else _MOE_CUTE_FC2_ROWS,
            one_cluster_route=True,
            sm103_lowm_moe_rows=_MOE_SM103_LOWM_ROWS,
            sm103_lowm_route_quant=True,
            sm103_fast_shared_fc1=True,
            sm103_fast_shared_fc2=True,
        )
        # Batch-1 attention-TP workers split each MoE call's experts over the two EP ranks.
        model_config.extra_attrs["moe_dynamic_ep"] = True
        # The router logits come as K-chunk partials from 12 rows per rank (SM100/SM103).
        model_config.extra_attrs["moe_router_partials_small_m"] = True
        super().__init__(model_config, *args, **kwargs)
        if model_config.use_cuda_graph:
            spec = model_config.spec_config
            tokens = spec.tokens_per_gen_step if spec is not None else 1
            self._mhc_graph_rows = max(model_config.cuda_graph_batch_sizes, default=0) * tokens
        self._ep2_p2p_channels = {}
        self._decoder_replay_observed = False
        self._decoder_replay_reuse_warning_emitted = False
        self.ced_kv_precompute = False
        self.decoder_replay_split, self.decoder_replay_window = self._resolve_replay_policy(
            model_config
        )
        self.encoder_replay_enabled = encoder_replay_enabled(
            max_num_tokens=model_config.max_num_tokens,
            replay_window=self.decoder_replay_window,
            supported=self.decoder_replay_split is not None and self.ced_kv_precompute,
        )
        # The CSA2 cache manager and its estimator follow this decision.
        model_config.extra_attrs["csa2_encoder_replay"] = self.encoder_replay_enabled
        # Model-loop index -> Engram layers whose WKV projections it launches early, measured with
        # head-sharded host tables (TP4 and TP8, up to 64 rows). The paired schedule launches
        # both projections at index 0 after one gather of the lookups. Other Engram layer sets
        # issue peer-memory gathers in layer order on every rank.
        capability = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
        self._engram_pair_on_consumer = capability == (10, 7) and mapping.tp_size == 8
        pair = capability == (10, 3) or self._engram_pair_on_consumer
        self._engram_projection_schedule = (
            ({0: (1, 14)} if pair else {0: (1,), 2: (14,)})
            if capability in ((10, 3), (10, 7))
            and tuple(getattr(self, "engram_layer_ids", None) or ()) == (1, 14)
            and mapping.tp_size in (4, 8)
            and not mapping.has_pp()
            and mapping.cp_size == 1
            and not mapping.enable_attention_dp
            and model_config.pretrained_config.hidden_size == 5120
            else {}
        )
        if self.use_engram and self._engram_projection_schedule and is_blackwell_datacenter():
            # The model stream joins this stream before layer 0: it runs at the decode priority.
            self._prologue_stream = torch.cuda.Stream(
                priority=decode_stream_priority(model_config.max_num_tokens)
            )
        self._engram_context_overlap = self._supports_engram_context_overlap(model_config)
        schedule = _ENGRAM_CONTEXT_SCHEDULE if self._engram_context_overlap else {}
        layers = list(schedule)
        # A lookup starts on the Engram stream after the previous Engram layer's projection.
        self._engram_lookup_start = {
            layer: 0 if previous is None else schedule[previous][0] + 1
            for previous, layer in zip([None, *layers], layers)
        }
        self._engram_lookup_ctas = {layer: ctas for layer, (_, ctas) in schedule.items()}
        self._engram_projection_layers = {after: layer for layer, (after, _) in schedule.items()}
        bounded_replay_on_generation = model_config.extra_attrs.get(
            "bounded_replay_on_generation", False
        )
        if bounded_replay_on_generation and self.decoder_replay_split is None:
            raise ValueError(
                "bounded_replay_on_generation requires supported decoder bounded replay"
            )
        self.disagg_remote_tail_replay = bounded_replay_on_generation
        self.disagg_context_only = disagg_context_decoder_skipping_enabled(
            bounded_replay_on_generation
        )
        spec = getattr(model_config, "spec_config", None)
        if (
            self.disagg_context_only
            and getattr(getattr(spec, "spec_dec_mode", None), "is_dspark", lambda: False)()
        ):
            raise ValueError("Remote-tail context workers must disable DSpark")
        if self.disagg_context_only and not self.disagg_remote_tail_replay:
            raise ValueError(
                "Context decoder skipping requires a supported remote-tail replay boundary"
            )
        if self.disagg_remote_tail_replay:
            logger.info(
                "DeepSeek-V4.1 disaggregated remote-tail replay enabled: "
                f"eligible context workers stop before layer {self.decoder_replay_split} "
                f"after the prompt prefix, and generation workers replay the final "
                f"{self.decoder_replay_window} prompt tokens through the full model. "
                "Set bounded_replay_on_generation=false to disable."
            )
        # Attention DP plans a decoder replay for every prefill batch, and every prefill of a
        # context-only worker is a remote-tail source: neither replays a whole-body graph.
        self.supports_prefill_cuda_graph = not (
            self.disagg_context_only
            or (
                mapping.enable_attention_dp
                and self.decoder_replay_split is not None
                and not self.disagg_remote_tail_replay
            )
        )
        # With breakable prefill CUDA graphs, attention DP replays the decoder pass from its
        # own graphs. Everything that could decline a forward is fixed here, so every rank
        # takes the same path.
        capture_layers = () if spec is None else None
        if (
            spec is not None
            and spec.spec_dec_mode.is_dspark()
            and spec.draft_is_embedded_in_target
            and spec.target_layer_ids
            and all(0 <= layer_id < self.num_hidden_layers for layer_id in spec.target_layer_ids)
        ):
            capture_layers = tuple(spec.target_layer_ids)
        if (
            model_config.extra_attrs.get("breakable_prefill_cuda_graph", False)
            and mapping.enable_attention_dp
            and self.decoder_replay_split is not None
            and not self.disagg_remote_tail_replay
            and capture_layers is not None
            and all(
                layer.self_attn.supports_row_split
                for layer in self.layers[self.decoder_replay_split : self.num_hidden_layers]
            )
        ):
            self._pass_capture_layer_ids = frozenset(capture_layers)
            pool = PassGraphPool()
            self._decoder_pass_graph = DecoderPassGraph(
                self._run_decoder_pass, self.decoder_replay_window, pool
            )
            # Encoder layers run their whole attention module and their Engram in eager breaks.
            # One-sided dispatch still sends unrouted rows to EP rank 0, a load that grows with
            # EP: pad freely up to EP 2.
            pads_freely = mapping.moe_ep_size <= 2 and all(
                routes_padding_nowhere(layer.mlp.experts)
                for layer in self.layers[: self.decoder_replay_split]
            )
            if all(layer_id >= self.decoder_replay_split for layer_id in capture_layers):
                self._encoder_pass_graph = EncoderPassGraph(
                    self._run_encoder_pass,
                    max_pad=None if pads_freely else ENCODER_MAX_PAD,
                    pool=pool,
                )

    def clear_blocks_cuda_graph(self, *, release_nccl_window_owners: bool = True) -> None:
        """Release model-owned encoder/decoder pass CUDA graphs on executor teardown.

        Args:
            release_nccl_window_owners: Whether to release shared NCCL window
                graph ownership when the last holder resets the pool.
        """
        for pass_graph in (self._encoder_pass_graph, self._decoder_pass_graph):
            if pass_graph is not None:
                pass_graph.reset(release_nccl_window_owners=release_nccl_window_owners)

    def prewarm_decode_kernels(self, max_num_tokens: int, verify_batches: bool) -> int:
        """Compile the mHC boundary kernels eager forwards choose by their row count, which a
        request would otherwise build at the first size that reaches one. ``verify_batches``
        changes nothing: eager verify batches take the same BF16, non-deferred boundaries."""
        return sum(
            hc.prewarm_boundary(max_num_tokens)
            for layer in self.layers
            for hc in (getattr(layer, "hc_attn", None), getattr(layer, "hc_ffn", None))
            if isinstance(hc, mHC)
        )

    def _precompute_engram_kv(
        self, layer_idx: int, embeddings: dict[int, torch.Tensor]
    ) -> dict[int, object]:
        targets, gather = self._engram_lookup_pair(layer_idx, embeddings)
        if gather is not None:
            return self._precompute_engram_kv_pair(targets, embeddings, gather)
        return {
            target: self.layers[target].engram.precompute_kv(embeddings[target])
            for target in targets
        }

    def _engram_lookup_pair(
        self, layer_idx: int, embeddings: dict[int, torch.Tensor]
    ) -> tuple[list[int], "LowLatencyAllGather | None"]:
        """The Engram layers whose projections layer ``layer_idx`` launches early, and the
        peer-memory gather that takes their two lookups in one plain launch, else None."""
        schedule = self._engram_projection_schedule
        first_lookup = embeddings.get(1)
        if (
            schedule
            and self._engram_pair_on_consumer
            and first_lookup is not None
            and first_lookup.shape[0] > _SM107_ENGRAM_PAIR_MAX_ROWS
        ):
            schedule = {0: (1,), 2: (14,)}
        targets = [
            target
            for target in schedule.get(layer_idx, ())
            if target in embeddings and self._engram_precompute_eligible(target, embeddings[target])
        ]
        if len(targets) == 2:
            first, second = (self.layers[target].engram for target in targets)
            gather = first._ll_allgather
            if (
                gather is not None
                and second._ll_allgather is gather
                and gather.supports_pair(embeddings[targets[0]], embeddings[targets[1]])
            ):
                return targets, gather
        return targets, None

    def _engram_precompute_eligible(self, target: int, local_embeddings: torch.Tensor) -> bool:
        engram = self.layers[target].engram
        return (
            0 < local_embeddings.shape[0] <= _ENGRAM_PRECOMPUTE_MAX_ROWS
            and engram.stream is not None
            and engram.multi_head_embedding.shard_heads
            and isinstance(engram.kv_proj, EngramFp8Projection)
        )

    def _precompute_engram_kv_pair(
        self,
        targets: list[int],
        embeddings: dict[int, torch.Tensor],
        gather: "LowLatencyAllGather",
    ) -> dict[int, object]:
        """Both lookups in one peer-memory gather, both projections on the Engram stream and both
        WKV shards in one gather where it takes them."""
        first, second = (self.layers[target].engram for target in targets)
        lookups = (embeddings[targets[0]], embeddings[targets[1]])
        caller_stream = torch.cuda.current_stream()
        for engram in (first, second):
            caller_stream.wait_event(engram.sync_event)
        combined = gather.gather_pair(*lookups)
        kv = [engram.project_combined(c) for engram, c in zip((first, second), combined)]
        if all(isinstance(entry, _EngramKvShard) for entry in kv):
            shards = (kv[0].shard, kv[1].shard)
            # Both projections are queued on the one Engram stream the gather then joins.
            if gather.supports_pair(*shards) and second.stream is first.stream:
                if self._engram_pair_on_consumer:
                    pair = _EngramKvPair.on_first_use(gather, shards, second.sync_event)
                else:
                    if self._engram_wkv_gather_event is None:
                        self._engram_wkv_gather_event = torch.cuda.Event()
                    pair = _EngramKvPair.launch_on(
                        gather, shards, first.stream, self._engram_wkv_gather_event
                    )
                return {target: _EngramKvPairShard(pair, i) for i, target in enumerate(targets)}
        return dict(zip(targets, kv))

    def mark_prologue_start(self, attn_metadata) -> None:
        """Called behind a step's first input correction: under the capture of a decode-only
        attention-TP step, record where its Engram lookups, embedding and stacked residual start."""
        # They read only graph inputs (cached hash rows, input ids), written before every replay.
        self._prologue_pending = False
        if (
            self._prologue_stream is not None
            and attn_metadata is not None
            and attn_metadata.num_contexts == 0
            and torch.cuda.is_current_stream_capturing()
            and not is_in_breakable_cuda_graph()
        ):
            if self._prologue_event is None:
                self._prologue_event = torch.cuda.Event()
            self._prologue_event.record()
            self._prologue_pending = True

    def _fork_prologue(self, input_ids: torch.Tensor) -> _PrologueFork | None:
        if self._prologue_start is None:
            return None
        return _PrologueFork(self, input_ids)

    def forward(self, attn_metadata, *args, **kwargs):
        from ..pyexecutor.ced_replay import uses_private_decoder_cache

        # The native tuning pass runs without multi-stream, so it never takes _mhc_split.
        # One local FFN boundary covers the coefficient shapes shared by all decoder layers.
        if (
            self._mhc_graph_rows
            and not do_multi_stream()
            and AutoTuner.get().is_tuning_mode
            and not torch.cuda.is_current_stream_capturing()
        ):
            for layer in self.layers:
                if (
                    isinstance(layer, DeepseekV41DecoderLayer)
                    and layer._mhc_coeff_stream is not None
                ):
                    layer.hc_ffn.tune_split_coefficients(self._mhc_graph_rows)
                    break

        self._prologue_start = self._prologue_event if self._prologue_pending else None
        self._prologue_pending = False
        attn_metadata.begin_model_forward()
        spec_metadata = kwargs.get("spec_metadata")
        if isinstance(spec_metadata, DSparkSpecMetadata):
            spec_metadata.context_capture_lens = None
        # The fused close normalizes the final state, so it is off when a speculative worker
        # captures the final hidden state (layer -1).
        is_capture = getattr(spec_metadata, "is_layer_capture", None)
        self._final_close_allowed = is_capture is None or not is_capture(-1)
        self._final_close_fused = False
        attn_metadata.mhc_final_normalized = False
        if self.disagg_context_only:
            mode = getattr(attn_metadata, "csa2_remote_tail_mode", None)
            if mode not in (None, "source"):
                raise ValueError("A context-only model cannot execute a remote-tail destination")
            # Profiling/warmup batches have no request handoff metadata. They
            # must exercise the same encoder-only path as serving requests.
            attn_metadata.csa2_remote_tail_mode = "source"
        requests = kwargs.get("context_requests")
        if (
            requests
            and not self.encoder_replay_enabled
            and not uses_private_decoder_cache(self, attn_metadata.kv_cache_manager)
            and not (
                attn_metadata.mapping is not None and attn_metadata.mapping.enable_attention_dp
            )
        ):
            kwargs.pop("context_requests", None)
            requests = None
        engram_streams = []
        # Engram's side stream intermittently broke startup inside breakable CUDA graphs, so a BCG
        # forward runs Engram on the model stream; eager prefill and decode-only batches keep it.
        if self.use_engram and is_in_breakable_cuda_graph():
            for layer_id in self.engram_layer_ids:
                engram = self.layers[layer_id].engram
                if engram is not None and engram.stream is not None:
                    engram_streams.append((engram, engram.stream, engram.sync_event))
                    engram.stream = None
                    engram.sync_event = None
        # Engram work in the eager breaks of an encoder-pass graph keeps the forward's decision.
        self._engram_overlap_decision = None
        if self._engram_context_overlap and attn_metadata.all_rank_num_tokens is not None:
            self._engram_overlap_decision = self._use_engram_context_overlap(attn_metadata)
        self._pending_direct_p2p_lookups = []
        try:
            output = super().forward(attn_metadata, *args, **kwargs)
            join_swa_refresh = getattr(attn_metadata, "join_swa_refresh_fork", None)
            if join_swa_refresh is not None:
                join_swa_refresh()
        finally:
            self._retire_pending_direct_p2p_lookups()
            self._prologue_start = None
            self._engram_overlap_decision = None
            for engram, stream, event in engram_streams:
                engram.stream = stream
                engram.sync_event = event
        # The logits processor skips its norm for a state the fused close normalized.
        attn_metadata.mhc_final_normalized = self._final_close_fused
        if isinstance(spec_metadata, DSparkSpecMetadata):
            spec_metadata.context_capture_lens = attn_metadata.csa2_decoder_capture_lens
        if requests and self.encoder_replay_enabled:
            from ..attention.backends.sparse.csa2.ced import complete_encoder_replay

            complete_encoder_replay(requests)
        return output

    def _compute_engram_hashes(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None,
        attn_metadata: CSA2TrtllmMetadata,
        *,
        token_mask: torch.Tensor | None = None,
        padded_num_tokens: int | None = None,
        refresh: bool = False,
    ) -> dict[int, torch.Tensor]:
        """Keep request history local and exclude graph padding from n-grams."""
        real_num_tokens = attn_metadata.num_tokens
        if padded_num_tokens is None:
            padded_num_tokens = input_ids.numel()
        if not 0 <= real_num_tokens <= input_ids.numel() <= padded_num_tokens:
            raise ValueError("Engram request tokens and padded input rows are inconsistent.")
        compute_hashes = (
            self.engram_hash_provider.refresh_captured_hashes
            if refresh
            else self.engram_hash_provider.compute_hashes
        )
        hashes = compute_hashes(
            input_ids.view(-1)[:real_num_tokens],
            seq_lens=attn_metadata.seq_lens_cuda,
            position_ids=None if position_ids is None else position_ids[..., :real_num_tokens],
            request_ids=attn_metadata.request_ids,
            seq_lens_host=attn_metadata.seq_lens,
            max_seq_len=getattr(attn_metadata.kv_cache_manager, "max_seq_len", None),
            padded_num_tokens=padded_num_tokens,
            **({"token_mask": token_mask[:real_num_tokens]} if token_mask is not None else {}),
            **({} if refresh else {"graph_shape": getattr(attn_metadata, "is_cuda_graph", False)}),
        )
        if not refresh and self._engram_adp_exchange is not None:
            # The forward's first exchanged lookup sends every layer's rows in one launch.
            self._engram_forward_hashes = hashes
        return hashes

    def _supports_engram_context_overlap(self, model_config: ModelConfig[PretrainedConfig]) -> bool:
        """Whether context batches can overlap the Engram layers' work with the model stream."""

        def packs_rows(engram) -> bool:
            # Packed rows feed the MXFP8 projection: 32-lane scale blocks, 128-lane K tiles per rank.
            table = engram.multi_head_embedding
            return (
                engram.exchanges_token_rows
                and engram.kv_proj.supports_packed_input()
                and getattr(table, "block_size", None) == 32
                and table.num_local_heads * table.embedding_dim % 128 == 0
            )

        return (
            model_config.mapping.tp_size == 2
            and self.use_engram
            and self.engram_layer_ids == list(_ENGRAM_CONTEXT_SCHEDULE)
            and all(packs_rows(self.layers[layer_id].engram) for layer_id in self.engram_layer_ids)
        )

    def _use_engram_context_overlap(self, attn_metadata: CSA2TrtllmMetadata) -> bool:
        """Whether this batch overlaps the Engram layers' work with the model stream. Every
        attention-DP rank decides alike, because all of them join the token exchanges."""
        if self._engram_overlap_decision is not None:
            return self._engram_overlap_decision
        return (
            self._engram_context_overlap
            # Breakable graphs detach the Engram streams and run on the model stream.
            and not is_in_breakable_cuda_graph()
            and max(attn_metadata.all_rank_num_tokens) > _ENGRAM_CONTEXT_MIN_TOKENS
        )

    def _engram_adp_overlap(self, metadata: CSA2TrtllmMetadata) -> bool:
        # Lookups start before the model selects an encoder graph. Its eager breaks
        # cannot guarantee the layer 0 fence or launch a lookup at layer 6.
        if (
            self._encoder_pass_graph is not None
            and getattr(metadata, "decoder_replay_plan", None) is not None
        ):
            return False
        exchange = self._engram_adp_exchange
        if (
            exchange is None
            or exchange.hash_done is None
            or metadata.mapping is None
            or not metadata.mapping.enable_attention_dp
            or self._engram_exchange_layers not in ((1,), tuple(_ENGRAM_ADP_SCHEDULE))
            or is_in_breakable_cuda_graph()
        ):
            return False

        # Overlapping both projections slows down small decode batches on SM103.
        # Use the same measured range on every rank, including empty ranks.
        counts = metadata.all_rank_num_tokens
        return (
            isinstance(counts, (list, tuple))
            and exchange.takes(counts)
            and _ENGRAM_ADP_MIN_ROWS <= max(counts) <= _ENGRAM_ADP_MAX_ROWS
        )

    def _engram_precompute_start_layer(
        self, layer_id: int, attn_metadata: CSA2TrtllmMetadata
    ) -> int:
        if self._use_engram_context_overlap(attn_metadata):
            return self._engram_lookup_start[layer_id]
        if layer_id in _ENGRAM_ADP_SCHEDULE and self._engram_adp_overlap(attn_metadata):
            # Leave the lookup stream free for the first projection.
            return _ENGRAM_ADP_SCHEDULE[layer_id]
        return 0

    def _precompute_engram(
        self,
        layer_id: int,
        hash_indices: torch.Tensor,
        dtype: torch.dtype,
        attn_metadata: CSA2TrtllmMetadata,
    ) -> torch.Tensor | _AttentionDPEngramEmbeddings | _StagedEngramLookup | _ExchangedEngramLookup:
        engram = self.layers[layer_id].engram
        if self._use_engram_context_overlap(attn_metadata):
            allow_p2p = False
            if self._engram_ep2_p2p_ready and not torch.cuda.is_current_stream_capturing():
                kvm = getattr(attn_metadata, "kv_cache_manager", None)
                impl = getattr(kvm, "impl", None) if kvm is not None else None
                # Decide once per kv_cache_manager.impl so the temporary ~4 GiB memory-profiling
                # KV cache manager does not permanently disable P2P once PyExecutor swaps in the
                # final serving KV cache manager (>16 GiB), while keeping 0 steady-state overhead.
                should_probe = self._engram_ep2_p2p_active is None or (
                    self._engram_ep2_p2p_active is False
                    and impl is not None
                    and impl is not self._engram_ep2_p2p_checked_kv_impl
                )
                if should_probe:
                    get_quota = getattr(impl, "get_quota", None) if impl is not None else None
                    has_getter = callable(get_quota)
                    local_quota = int(get_quota(0)) if callable(get_quota) else -1
                    # Collectively agree on post-profiling KV quota across TP=2 ranks once so
                    # both ranks always choose the same transport with zero steady-state overhead.
                    from ..distributed.communicator import Distributed

                    rank_quotas = Distributed.get(self.model_config.mapping).tp_allgather(
                        (has_getter, local_quota)
                    )
                    if not all(has_g for has_g, _ in rank_quotas):
                        self._engram_ep2_p2p_active = False
                        self._engram_ep2_p2p_checked_kv_impl = impl
                        logger.info(
                            "DeepSeek-V4.1 EP=2 Engram context transport: NCCL "
                            "(kv_cache_manager.impl.get_quota unavailable on at least one rank)."
                        )
                    elif all(quota > 0 for _, quota in rank_quotas):
                        active = all(
                            quota > _ENGRAM_EP2_P2P_MIN_KV_QUOTA_BYTES for _, quota in rank_quotas
                        )
                        self._engram_ep2_p2p_active = active
                        self._engram_ep2_p2p_checked_kv_impl = impl
                        quotas_gib = [round(q / (1 << 30), 2) for _, q in rank_quotas]
                        logger.info(
                            f"DeepSeek-V4.1 EP=2 Engram context transport: "
                            f"{'NVLink-5 P2P' if active else 'NCCL'} "
                            f"(kv_quota_gib={quotas_gib}, min_gib="
                            f"{_ENGRAM_EP2_P2P_MIN_KV_QUOTA_BYTES // (1 << 30)})."
                        )
                    else:
                        self._engram_ep2_p2p_zero_quota_probes += 1
                        if (
                            self._engram_ep2_p2p_zero_quota_probes
                            >= _ENGRAM_EP2_P2P_MAX_ZERO_QUOTA_PROBES
                        ):
                            self._engram_ep2_p2p_active = False
                            self._engram_ep2_p2p_checked_kv_impl = impl
                            logger.info(
                                "DeepSeek-V4.1 EP=2 Engram context transport: NCCL "
                                "(KV cache quota remained 0 across consecutive probes)."
                            )
                allow_p2p = bool(self._engram_ep2_p2p_active)
            if self._ep2_p2p_channels is None:
                self._ep2_p2p_channels = {}
            staged = engram.precompute_lookup(
                hash_indices,
                attn_metadata.all_rank_num_tokens,
                max_ctas=self._engram_lookup_ctas[layer_id],
                allow_p2p=allow_p2p,
                ep2_max_tokens=self._engram_ep2_p2p_max_tokens,
                channel_store=self._ep2_p2p_channels,
                capability_verified=True if allow_p2p else None,
            )
            if (
                self._pending_direct_p2p_lookups is not None
                and getattr(staged, "direct_p2p_info", None) is not None
            ):
                self._pending_direct_p2p_lookups.append((engram, staged))
            return staged
        if self._engram_adp_exchange is not None:
            exchanged = self._precompute_engram_exchange(
                layer_id, hash_indices, dtype, attn_metadata
            )
            if exchanged is not None:
                return exchanged
        return engram.precompute(
            hash_indices,
            dtype=dtype,
            all_rank_num_tokens=attn_metadata.all_rank_num_tokens,
            after=self._prologue_start,
        )

    def _precompute_engram_exchange(
        self,
        layer_id: int,
        hash_indices: torch.Tensor,
        dtype: torch.dtype,
        attn_metadata: CSA2TrtllmMetadata,
    ) -> _ExchangedEngramLookup | None:
        """The peer-memory exchange: the forward's first Engram layer exchanges every layer's
        hash rows. Each layer then pushes its owned rows on the Engram stream and
        records the layer's lookup event. None where the forward keeps the NCCL path; that
        decision reads only the token counts every rank holds, so every rank makes the same one."""
        exchange = self._engram_adp_exchange
        counts = attn_metadata.all_rank_num_tokens
        if not isinstance(counts, (list, tuple)) or not exchange.takes(counts):
            self._engram_adp_round = None
            return None
        engram: DeepseekV41Engram = self.layers[layer_id].engram
        table = engram.multi_head_embedding
        if dtype != table.dtype:
            raise ValueError(
                "The Engram ADP exchange needs the Engram lookup in the table dtype "
                f"({table.dtype}), got {dtype}"
            )
        layer_index = self._engram_exchange_layers.index(layer_id)
        caller = torch.cuda.current_stream()
        stream: torch.cuda.Stream = engram.stream if engram.stream is not None else caller
        if layer_index == 0:
            hashes = self._engram_forward_hashes or {}
            rows = tuple(hashes.get(layer) for layer in self._engram_exchange_layers)
            if rows[0] is not hash_indices or any(row is None for row in rows):
                raise RuntimeError(
                    "Engram ADP exchange: the forward's hash rows are not the ones being looked up"
                )
            start = engram.exchange_start
            group_counts = list(counts[start : start + engram.exchange_size])
            if (
                stream != caller
                and max(counts) <= _ENGRAM_ADP_HASH_MAX_ROWS
                and self._engram_adp_overlap(attn_metadata)
            ):
                stream.wait_stream(caller)
                with torch.cuda.stream(stream):
                    current = exchange.exchange_hashes(rows, group_counts, gather_hashes=False)
                    current.hash_done = exchange.hash_done
                    current.hash_done.record(stream)
                for row in rows:
                    row.record_stream(stream)
                self._engram_adp_round = current
            else:
                self._engram_adp_round = exchange.exchange_hashes(
                    rows, group_counts, gather_hashes=False
                )
        round_ = self._engram_adp_round
        if round_ is None or round_.hashes[layer_index] is not hash_indices:
            raise RuntimeError(
                f"Engram ADP exchange: layer {layer_id} has no exchanged round in this forward"
            )
        if round_.hash_done is not None:
            if layer_index != 0:
                stream.wait_event(round_.hash_done)
        elif stream != caller:
            stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            exchange.push(round_, layer_index, table)
            if engram.sync_event is not None:
                engram.sync_event.record()
        if stream != caller:
            round_.gathered.record_stream(stream)
            round_.counts.record_stream(stream)
        return _ExchangedEngramLookup(exchange, round_, layer_index)

    def release_ep2_p2p_channels(self) -> None:
        """Drain and release this engine's owned EP=2 P2P channels."""
        if not self._ep2_p2p_channels:
            return
        from ..distributed.ep2_ctx_p2p import release_ep2_p2p_channels

        release_ep2_p2p_channels(self._ep2_p2p_channels)  # type: ignore[arg-type]

    def _retire_pending_direct_p2p_lookups(self) -> None:
        """Retire any staged direct-P2P lookups left unconsumed by an aborted forward so host
        and device epoch/credit counters stay synchronized for subsequent forwards."""
        pending = self._pending_direct_p2p_lookups
        self._pending_direct_p2p_lookups = None
        if not pending:
            return
        from ..distributed.ep2_ctx_p2p import ep2_engram_direct_retire

        caller_stream = torch.cuda.current_stream()
        device = torch.device("cuda", torch.cuda.current_device())
        for engram, lookup in pending:
            direct_info = lookup.direct_p2p_info
            if direct_info is None:
                continue
            try:
                lookup_event = getattr(engram, "_context_lookup_event", None)
                if lookup_event is not None:
                    caller_stream.wait_event(lookup_event)
                ep2_engram_direct_retire(direct_info, device)
            except Exception as exc:
                logger.warning(f"Failed to retire aborted EP=2 direct P2P Engram lookup: {exc}")

    def _engram_after_attention_callback(
        self,
        layer_idx: int,
        embeddings: dict[int, Any],
        attn_metadata: CSA2TrtllmMetadata,
    ) -> Callable[[], None] | None:
        target = self._engram_projection_layers.get(layer_idx)
        if target is None or not self._use_engram_context_overlap(attn_metadata):
            candidate = layer_idx + 1
            if candidate not in _ENGRAM_ADP_SCHEDULE or not self._engram_adp_overlap(attn_metadata):
                return None
            exchanged = embeddings.get(candidate)
            if not isinstance(exchanged, _ExchangedEngramLookup):
                return None
            done = exchanged.round.hash_done if exchanged.layer_index == 0 else None
            module = self.layers[candidate].engram
            stream: torch.cuda.Stream | None = module.stream
            pushed: torch.cuda.Event | None = module.sync_event
            if stream is None or pushed is None or stream == torch.cuda.current_stream():
                return None

            def project_adp() -> None:
                caller = torch.cuda.current_stream()
                if done is not None:
                    caller.wait_event(done)
                # Join our push before entering a collective, even on empty ranks.
                # A peer may need these rows to make progress. Wait on the original
                # recording before reusing this event for the consumer's KV wait.
                caller.wait_event(pushed)
                if exchanged.local_num_tokens > 0:
                    stream.wait_stream(caller)
                    with torch.cuda.stream(stream):
                        kv = module.kv_proj(exchanged.receive(zero_copy=True))
                        pushed.record()
                    kv.record_stream(caller)
                    embeddings[candidate] = _PrecomputedEngramKV(kv)

            return project_adp
        lookup = embeddings[target]

        def project() -> None:
            engram = self.layers[target].engram
            embeddings[target] = engram.project_lookup(lookup)
            pending = self._pending_direct_p2p_lookups
            if pending:
                for idx, (_, staged) in enumerate(pending):
                    if staged is lookup:
                        pending.pop(idx)
                        break

        return project

    def _resolve_replay_policy(
        self, model_config: ModelConfig[PretrainedConfig]
    ) -> Tuple[Optional[int], int]:
        """``(first replayed layer, window)``, or ``(None, 0)`` if the model cannot replay.

        The final unpooled KV source can publish its full-sequence cache before
        the query pass is narrowed. On the released checkpoint this is layer 20:
        its Q, index selection, attention and MoE then run only on the tail.
        Other topologies retain the conservative split after the last source.

        Retain one SWA window, enlarged only for an embedded DSpark capture
        window. This report-style policy is approximate across stacked SWA
        layers. Global KV/index keys must be complete before queries are narrowed;
        decoder-side Engram, PP/CP and unsupported capture contracts fall back
        to full prefill. Attention DP exchanges the final planned row counts
        before the layer loop and switches every rank at the Decoder boundary.
        """
        if not decoder_bounded_replay_enabled():
            return None, 0

        def refuse(reason: str) -> Tuple[None, int]:
            self.ced_kv_precompute = False
            logger.warning(
                "DeepSeek-V4.1 decoder bounded replay was requested but "
                f"{reason}; running full decoder prefill."
            )
            return None, 0

        sparse_config = model_config.sparse_attention_config
        if sparse_config is None:
            return refuse("no CSA2 layout establishes global cache ownership")
        layout = sparse_config.to_sparse_params(
            pretrained_config=model_config.pretrained_config
        ).layout
        kv_sources = layout.kv_source_layer_ids
        if not kv_sources:
            return refuse("no kv_source_layer_ids establish a cache-independent decoder suffix")
        if any(
            not isinstance(src, int) or src < 0 or src >= self.num_hidden_layers
            for src in kv_sources
        ):
            return refuse("kv_source_layer_ids do not identify valid backbone layers")
        mapping = model_config.mapping
        if mapping.pp_size != 1 or mapping.cp_size != 1:
            return refuse("the replay boundary supports only PP=1 and CP=1")
        spec_config = getattr(model_config, "spec_config", None)
        if mapping.enable_attention_dp and model_config.extra_attrs.get(
            "bounded_replay_on_generation", False
        ):
            if spec_config is not None and not (
                spec_config.spec_dec_mode.is_dspark() and spec_config.draft_is_embedded_in_target
            ):
                return refuse(
                    "attention-DP remote-tail replay requires embedded DSpark speculation"
                )
            # An idle context rank must stop at the same layer as active ranks,
            # otherwise their MoE collectives diverge. Pruned context workers
            # force source routing even for warmup and dummy batches; generation
            # workers always execute every layer, including remote-tail batches.
            role = os.environ.get("TRTLLM_DISAGG_ROLE")
            if role != "generation" and not disagg_context_decoder_skipping_enabled(
                model_config.extra_attrs.get("bounded_replay_on_generation", False)
            ):
                return refuse(
                    "attention-DP remote-tail replay requires an explicit generation role "
                    "or a context role with decoder weight skipping enabled"
                )
        swa_window = layout.window_size
        if not isinstance(swa_window, int) or isinstance(swa_window, bool) or swa_window <= 0:
            return refuse("the effective SWA window is not a known positive integer")
        last_source = int(max(kv_sources))
        split = last_source + 1
        if last_source < self.num_hidden_layers:
            attention = self.layers[last_source].self_attn
            if (
                attention.compressor is not None
                and attention.layer.mode == CSA2Mode.FULL
                and hasattr(attention, "index_wk")
                and attention.layer.compress_ratio == 1
            ):
                split = last_source
                self.ced_kv_precompute = True
        if split >= self.num_hidden_layers:
            return refuse("there are no decoder layers after the last full KV producer")
        late_engram = [idx for idx in getattr(self, "engram_layer_ids", ()) or () if idx >= split]
        if late_engram:
            return refuse(f"Engram layers {late_engram} need unsupported replay re-indexing")
        # Global KV and index keys must not depend on narrowed query states.
        # Check the constructed modules, not just the source-layer declaration.
        full_sources = {
            src for src in kv_sources if src < split or src == split and self.ced_kv_precompute
        }
        for idx in range(split, self.num_hidden_layers):
            attention = self.layers[idx].self_attn
            precomputed_source = self.ced_kv_precompute and idx == split
            if attention.compressor is not None and not precomputed_source:
                return refuse(f"layer {idx} still produces global KV from replayed states")
            plan = attention.layer
            if plan.compress_ratio != 0 and plan.kv_source not in full_sources:
                return refuse(f"layer {idx} has no full-encoder global KV source")
            if hasattr(attention, "index_wq_b"):
                if plan.kv_source not in full_sources:
                    return refuse(f"layer {idx} has no full-encoder index-key source")
                if hasattr(attention, "index_wk") and not precomputed_source:
                    return refuse(f"layer {idx} still projects index keys from replayed states")

        window = swa_window
        if spec_config is not None:
            if (
                not spec_config.spec_dec_mode.is_dspark()
                or not spec_config.draft_is_embedded_in_target
            ):
                return refuse("this speculative worker has no proven bounded capture contract")
            draft_window = getattr(model_config.pretrained_config, "sliding_window", None)
            captures = spec_config.target_layer_ids
            if (
                not isinstance(draft_window, int)
                or isinstance(draft_window, bool)
                or draft_window <= 0
                or not captures
                or any(
                    not isinstance(c, int) or not 0 <= c < self.num_hidden_layers for c in captures
                )
            ):
                return refuse(
                    "the embedded DSpark window or validated entry-capture layers are unknown"
                )
            window = max(window, draft_window)
        window = bounded_replay_tokens(window)
        logger.info(
            f"DeepSeek-V4.1 decoder bounded replay enabled: layers {split}-"
            f"{self.num_hidden_layers - 1} replay over a {window}-token window "
            f"(approximate, kv sources {sorted(int(s) for s in kv_sources)}). "
            "Set TRTLLM_V41_DECODER_BOUNDED_REPLAY=0 for full decoder prefill."
        )
        return split, window

    def prepare_adp_inputs(
        self,
        attn_metadata: CSA2TrtllmMetadata,
        *,
        all_token_states_required: bool,
        requests: list["LlmRequest"] | None = None,
    ) -> None:
        """Fix local execution rows before exchanging Encoder/Decoder counts.

        Direct ADP callers use this before the normal input count exchange too;
        full-state requirements must not change after counts are exchanged.
        """
        attn_metadata.decoder_replay_plan = self._make_bounded_replay_plan(
            attn_metadata, all_token_states_required, requests
        )

    def _plan_bounded_replay(
        self,
        attn_metadata: CSA2TrtllmMetadata,
        all_token_states_required: bool,
        requests: list["LlmRequest"] | None = None,
    ) -> tuple[int | None, DecoderReplayPlan | None]:
        from ..pyexecutor.ced_replay import requires_full_decoder_prefill
        from ..utils import get_per_request_prefill_cuda_graph_flag

        if attn_metadata.mapping is not None and attn_metadata.mapping.enable_attention_dp:
            # Padding selection follows the count exchange and is group-uniform.
            # Captured forwards retain the full, padded input on every rank.
            if attn_metadata.is_cuda_graph or get_per_request_prefill_cuda_graph_flag():
                return None, None
            plan = getattr(attn_metadata, "decoder_replay_plan", None)
            if plan is not None:
                if plan.replay_all_rank_num_tokens is None:
                    raise ValueError("Exchange ADP token counts after prepare_adp_inputs().")
                if (
                    plan.saved_all_rank_num_tokens != attn_metadata.all_rank_num_tokens
                    or plan.saved_all_rank_num_tokens[attn_metadata.mapping.tp_rank]
                    != (attn_metadata.padded_num_tokens or attn_metadata.num_tokens)
                ):
                    raise ValueError("ADP input rows changed after exchanging token counts.")
                if (
                    plan.replays_local_tokens
                    and all_token_states_required
                    and not (requests and any(requires_full_decoder_prefill(r) for r in requests))
                ):
                    raise ValueError(
                        "Full token states must be requested in prepare_adp_inputs(), "
                        "before exchanging ADP token counts."
                    )
        else:
            plan = getattr(attn_metadata, "decoder_replay_plan", None)
            if plan is None:
                plan = self._make_bounded_replay_plan(
                    attn_metadata, all_token_states_required, requests
                )
        if plan is None:
            return None, None
        if plan.replays_local_tokens and not self._decoder_replay_observed:
            self._decoder_replay_observed = True
            logger.info(
                f"DeepSeek-V4.1 decoder bounded replay engaged: "
                f"{plan.num_replay_tokens} of {plan.num_encoder_tokens} rows re-run "
                f"from layer {self.decoder_replay_split}."
            )
        return self.decoder_replay_split, plan

    def _make_bounded_replay_plan(
        self,
        attn_metadata: CSA2TrtllmMetadata,
        all_token_states_required: bool,
        requests: list["LlmRequest"] | None = None,
    ) -> DecoderReplayPlan | None:
        """Replay the decoder half over the last ``n_win`` rows, when that is legal.

        ``all_token_states_required`` is the caller's answer to "does anything
        downstream read a hidden state that is not the last of its sequence" --
        context logits, in practice. The replayed pass produces no such rows, so a
        caller that needs them gets the ordinary single pass.
        """
        from ..pyexecutor.ced_replay import (
            requires_full_decoder_prefill,
            uses_private_decoder_cache,
        )

        if (
            self.decoder_replay_split is None
            or (is_in_breakable_cuda_graph() and self.disagg_remote_tail_replay)
            or (
                attn_metadata.mapping is not None
                and attn_metadata.mapping.enable_attention_dp
                and self.disagg_remote_tail_replay
            )
            or getattr(attn_metadata, "csa2_remote_tail_mode", None) is not None
        ):
            return None
        allow_replay = not all_token_states_required or bool(
            requests and any(requires_full_decoder_prefill(r) for r in requests)
        )
        private_decoder = uses_private_decoder_cache(self, attn_metadata.kv_cache_manager)
        if not private_decoder and getattr(
            attn_metadata.kv_cache_manager, "enable_block_reuse", False
        ):
            if not self._decoder_replay_reuse_warning_emitted:
                logger.warning(
                    "DeepSeek-V4.1 decoder bounded replay is disabled because KV block reuse "
                    "is enabled. Replayed decoder SWA is approximate and must not be published "
                    "for prefix caching. Set kv_cache_config.enable_block_reuse=False to use "
                    "bounded replay; running full decoder prefill."
                )
                self._decoder_replay_reuse_warning_emitted = True
            allow_replay = False
        return plan_decoder_replay(
            attn_metadata,
            self.decoder_replay_window,
            requests,
            private_decoder=private_decoder,
            allow_replay=allow_replay,
        )

    def _remote_tail_boundary(self, attn_metadata) -> Optional[int]:
        if not self.disagg_remote_tail_replay:
            return None
        mode = getattr(attn_metadata, "csa2_remote_tail_mode", None)
        if mode in ("source", "destination") or (
            is_in_breakable_cuda_graph() and not self.disagg_context_only
        ):
            return self.decoder_replay_split
        return None

    def _enter_remote_tail_boundary(
        self, attn_metadata, hc_state: HCState
    ) -> tuple[torch.Tensor | None, HCState]:
        """Materialize boundary GLOBAL and either finish the source or enter replay."""
        hc_state = self._resolve_hc_state(hc_state)
        if is_in_breakable_cuda_graph() and not self.disagg_context_only:

            def prepare_destination(residual: torch.Tensor, pre_mix: torch.Tensor) -> None:
                attn_metadata.csa2_precomputed_kv_layers.clear()
                mode = attn_metadata.csa2_remote_tail_mode
                if mode is None:
                    return
                if mode != "destination":
                    raise ValueError(f"unknown CSA2 remote-tail mode {mode!r}")
                real_tokens = attn_metadata.num_tokens
                if real_tokens > residual.shape[0]:
                    raise ValueError("CSA2 remote-tail rows exceed the padded graph input")
                if self.ced_kv_precompute:
                    prepare_ced_global_kv(
                        self.layers[self.decoder_replay_split],
                        HCState.resolved(residual[:real_tokens], pre_mix=pre_mix[:real_tokens]),
                        attn_metadata,
                    )
                enter_remote_tail_decoder(attn_metadata, attn_metadata.csa2_remote_tail_starts)

            eager_on_graph(prepare_destination)(hc_state.residual, hc_state.pre_mix)
            return None, hc_state

        collapsed = None
        if self.ced_kv_precompute:
            collapsed = prepare_ced_global_kv(
                self.layers[self.decoder_replay_split], hc_state, attn_metadata
            )
        mode = attn_metadata.csa2_remote_tail_mode
        if mode == "source":
            # The boundary owner already collapsed this resolved state before
            # its input norm. Return that same pre-norm value to the output
            # epilogue without a second collapse or any cross-forward storage.
            if collapsed is None:
                collapsed = self._finalize_hc_state(hc_state)
            return collapsed, hc_state
        if mode != "destination":
            raise ValueError(f"unknown CSA2 remote-tail mode {mode!r}")
        enter_remote_tail_decoder(attn_metadata, attn_metadata.csa2_remote_tail_starts)
        return None, hc_state

    def _enter_bounded_replay(
        self,
        plan: DecoderReplayPlan,
        attn_metadata: CSA2TrtllmMetadata,
        position_ids: torch.Tensor | None,
        input_ids: torch.Tensor | None,
        hc_state: HCState,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, HCState]:
        """Resolve deferred mHC state, then compact token rows and rebuild metadata."""
        from ..pyexecutor.ced_replay import uses_private_decoder_cache

        if not plan.updates_local_metadata:
            enter_decoder_replay(attn_metadata, plan)
            return position_ids, input_ids, hc_state
        hc_state = self._resolve_hc_state(hc_state)
        if self.ced_kv_precompute:
            prepare_ced_global_kv(self.layers[self.decoder_replay_split], hc_state, attn_metadata)
        enter_decoder_replay(
            attn_metadata,
            plan,
            self.decoder_replay_split
            if uses_private_decoder_cache(self, attn_metadata.kv_cache_manager)
            else None,
        )
        attn_metadata.csa2_replay_query_rows = plan.rows
        return (
            gather_replayed_rows(position_ids, plan),
            gather_replayed_rows(input_ids, plan),
            HCState.resolved(
                gather_replayed_rows(hc_state.residual, plan),
                pre_mix=gather_replayed_rows(hc_state.pre_mix, plan),
            ),
        )

    def _run_encoder_layers(
        self,
        attn_metadata,
        inputs_embeds,
        position_ids,
        input_ids,
        *,
        replay_at,
        image_mask=None,
        engram=None,
    ):
        """Run the encoder pass from its graph at a token bucket's shape when one fits.

        Every attention-DP rank decides alike: from the configuration, the bounded-replay
        boundary, the exchanged token counts and the autotuner state.
        """
        graph = self._encoder_pass_graph
        if graph is None or replay_at is None or input_ids is None or position_ids is None:
            return None
        bucket = graph.select(attn_metadata)
        if bucket is None:
            return None
        lookups, events, launch = engram if engram is not None else (None, None, None)
        state = graph.run(
            bucket,
            attn_metadata,
            inputs_embeds,
            position_ids,
            input_ids,
            image_mask,
            engram=lookups,
            engram_events=events,
            launch_engram=launch,
        )
        return state, replay_at

    def _run_encoder_pass(
        self,
        inputs_embeds,
        position_ids,
        input_ids,
        attn_metadata,
        live,
        image_mask=None,
        unrouted_rows=None,
    ):
        """The body of the encoder-pass graph; the forward's Engram work (lookups that start at a
        layer, context projections after an attention, mixing) runs in eager breaks."""
        hc_state = self._init_hc_state(torch.stack([inputs_embeds] * self.hc_mult, dim=1))
        for idx, layer in enumerate(self.layers[: self.decoder_replay_split]):
            project = None
            if idx in self._engram_projection_layers:

                def project(after=idx):
                    # Collective projection callback must run on every rank (including rows == 0)
                    # whenever a live forward replay is active; live.engram is None during capture.
                    if live.engram is not None:
                        with live.live_counts():
                            work = self._engram_after_attention_callback(
                                after, live.engram, live.attn_metadata
                            )
                            if work is not None:
                                work()

            hc_state = layer(
                position_ids=position_ids,
                hc_state=hc_state,
                attn_metadata=attn_metadata,
                input_ids=input_ids,
                engram_embeddings=_LIVE_ENGRAM if layer.engram is not None else None,
                live_rows=live,
                after_live_rows=project,
                unrouted_rows=unrouted_rows,
                **({"image_mask": image_mask} if image_mask is not None else {}),
            )
        return self._resolve_hc_state(hc_state)

    def _run_replayed_layers(
        self, start, attn_metadata, position_ids, input_ids, hc_state, **layer_kwargs
    ):
        """Run the decoder pass at a graph bucket's shape when one fits, else eagerly."""
        graph = self._decoder_pass_graph
        bucket = (
            None if graph is None or is_in_breakable_cuda_graph() else graph.select(attn_metadata)
        )
        if bucket is None:
            return super()._run_replayed_layers(
                start, attn_metadata, position_ids, input_ids, hc_state, **layer_kwargs
            )
        return graph.run(
            bucket,
            attn_metadata,
            self._resolve_hc_state(hc_state),
            position_ids,
            input_ids,
            image_mask=layer_kwargs.get("image_mask"),
            spec_metadata=layer_kwargs.get("spec_metadata"),
        )

    def _run_decoder_pass(
        self,
        residual,
        pre_mix,
        position_ids,
        input_ids,
        attn_metadata,
        row_split,
        image_mask=None,
        unrouted_rows=None,
    ):
        """The body of the decoder-pass graph."""
        hc_state = HCState.resolved(residual, pre_mix=pre_mix)
        for layer in self.layers[self.decoder_replay_split : self.num_hidden_layers]:
            hc_state = layer(
                position_ids=position_ids,
                hc_state=hc_state,
                attn_metadata=attn_metadata,
                input_ids=input_ids,
                row_split=row_split,
                capture_rows=row_split if layer.layer_idx in self._pass_capture_layer_ids else None,
                unrouted_rows=unrouted_rows,
                **({"image_mask": image_mask} if image_mask is not None else {}),
            )
        return self._resolve_hc_state(hc_state)

    def _exit_bounded_replay(self, plan, attn_metadata, hidden_states):
        """Restore the output layout and metadata after successful Decoder execution."""
        hidden_states = scatter_replayed_rows(hidden_states, plan)
        exit_decoder_replay(attn_metadata, plan)
        attn_metadata.csa2_decoder_capture_lens = tuple(
            plan.replay_seq_lens[: attn_metadata.num_contexts].tolist()
        )
        attn_metadata.csa2_precomputed_kv_layers.clear()
        return hidden_states

    def _resolve_hc_state(self, hc_state: HCState) -> HCState:
        """Materialize a deferred post update using any layer's parameter-free mapping."""
        hc_state.wait_coefficients()
        if not hc_state.is_deferred:
            return hc_state
        residual = self.layers[0].hc_attn.post_mapping(
            x=hc_state.reduced_x_prev(),
            residual=hc_state.residual,
            post_layer_mix=hc_state.post_mix,
            comb_res_mix=hc_state.comb_mix,
        )
        return HCState.resolved(residual, pre_mix=hc_state.pre_mix)

    def _init_hc_state(self, hidden_states: torch.Tensor) -> HCState:
        """Seed the lagged ``pre`` with the reference's one-hot.

        ``make_identity_pre_mix`` (model.py:1159) is ``zeros(..., hc_mult)`` with
        ``[..., 0] = 1.0`` -- a one-hot on stream 0, *not* ones and not
        ``1 / hc_mult``. Since layer 0 receives four identical copies of the
        embedding (``h.unsqueeze(2).repeat(...)``), the resulting collapse returns
        the embedding unscaled; a ones seed would hand layer 0 four times the
        embedding, and a uniform ``1/mult`` seed would be right only by accident
        of the streams being identical -- and would diverge the moment engram
        fires on layer 0.
        """
        rows = hidden_states.shape[0]
        key = (rows, hidden_states.device)
        cache = self.__dict__.setdefault("_identity_pre_mixes", {})
        pre_mix = cache.get(key)
        if pre_mix is None:
            pre_mix = hidden_states.new_zeros((rows, self.hc_mult, 1), dtype=torch.float32)
            pre_mix[:, 0, :] = 1.0
            # Cached read-only, so a captured decode step launches no kernel for its seed.
            if (
                rows <= _STATIC_PRE_MIX_MAX_ROWS
                and is_blackwell_datacenter()
                and not torch.cuda.is_current_stream_capturing()
            ):
                cache[key] = pre_mix
        return HCState.resolved(hidden_states, pre_mix=pre_mix)

    def _finalize_hc_state(self, hc_state: HCState) -> torch.Tensor:
        """Close the stream with the last layer's trailing ``pre``.

        The reference runs ``h = layer.hc_pre(h, pre_mix)`` after the loop
        (model.py:1268) using the last block's ``ffn_pre`` -- one more collapse
        with the same coefficients every other sublayer boundary uses, rather
        than V4's separately-parameterized ``hc_head``. Returns plain
        ``[N, hidden]``; ``DeepseekV4LogitsProcessor`` then applies ``norm`` and
        the head, matching ``head(norm(h))``, unless ``_fused_final_close`` returns
        ``norm(h)`` itself.
        """
        normalized = self._fused_final_close(hc_state)
        if normalized is not None:
            return normalized
        hc_state = self._resolve_hc_state(hc_state)
        return mHC.collapse(hc_state.residual, hc_state.pre_mix)

    def _fused_final_close(self, hc_state: HCState) -> Optional[torch.Tensor]:
        """``norm(h)`` from one boundary launch (all-reduce of the last MoE partial under TP, post
        update, collapse with the last ``pre``, final RMSNorm), or None where it does not apply:
        the forward reads the un-normalized final state (``_final_close_allowed``), the state is
        resolved, its rows do not take split boundaries, or a TP layer left no partial for an
        in-boundary all-reduce."""
        if not self._final_close_allowed or not hc_state.is_deferred or hc_state.pre_mix is None:
            return None
        rows = hc_state.residual.shape[0]
        last = self.layers[self.num_hidden_layers - 1]
        if not last._mhc_split(rows, coefficients=False):
            return None
        if hc_state.x_prev_allreduce is None:
            if not self.model_config.mapping.enable_attention_dp:
                return None
            # Attention DP leaves no partial to all-reduce: the plain critical half closes the state.
            joined = hc_state.coeff_event is not None
            hc_state.wait_coefficients()
            _, normalized = mhc_post_collapse_norm(
                hc_state.x_prev,
                hc_state.residual,
                hc_state.post_mix,
                hc_state.comb_mix,
                hc_state.pre_mix,
                self.norm.weight,
                self.norm.variance_epsilon,
                residual_after_wait=not joined,
            )
            self._final_close_fused = True
            return normalized
        allreduce = last._mhc_fused_allreduce()
        if allreduce is None:
            return None
        hc_state.wait_coefficients()
        _, normalized = mhc_allreduce_post_collapse_norm(
            hc_state.x_prev,
            hc_state.residual,
            hc_state.post_mix,
            hc_state.comb_mix,
            hc_state.pre_mix,
            self.norm.weight,
            self.norm.variance_epsilon,
            allreduce,
        )
        self._final_close_fused = True
        return normalized

    # The descriptor fields a *constructed* layer observably owns. Everything
    # else on ``DeepseekV41LayerDescriptor`` is either bookkeeping only the
    # config knows (which layer sources which cache, ``kind``) or a statement
    # about weights that do not exist until load time (``owns_indexer_wk``,
    # ``compressor_wkv_dtype`` -- an index source that is not a kv source still
    # builds an ``Indexer`` whose ``wk`` gets zero-filled, so the module cannot
    # answer who owns the real ``wk``). Those are emitted but not cross-checked.
    @staticmethod
    def _observe_layer(layer, layer_idx: int) -> Dict[str, Any]:
        """Read the topology a constructed decoder layer actually got.

        CSA2 construction stores the lowered layout, the resolved layer plan,
        and the owned projections. Reading those objects needs no request KV
        cache or runtime metadata.

        The point of going through the *modules* rather than re-reading the
        config is that this is the only thing that fails when the sparse config
        never reaches the attention layer. A config-only dump would agree with
        the reference-derived plan even with ``sparse_attention_config=None``,
        because both sides would be reading the same ``config.json``.
        """
        attn = layer.self_attn
        sparse_params = getattr(attn, "sparse_params", None)
        if sparse_params is None:
            raise ValueError(
                f"layer {layer_idx}: CSA2 sparse parameters are absent; "
                "ModelConfig.from_pretrained must derive CSA2SparseAttentionConfig. The "
                "topology in the checkpoint config is then invisible to the "
                "attention stack."
            )
        layout = sparse_params.layout
        plan = attn.layer
        rope = attn.pos_embd_params
        return {
            "compress_ratio": plan.compress_ratio,
            "has_long_range": plan.compress_ratio != 0,
            "pools_kv": plan.compress_ratio == 2,
            "pool_factor": max(1, plan.compress_ratio),
            "rope_theta": float(rope.rope.theta),
            "yarn_enabled": rope.type is PositionEmbeddingType.yarn,
            "window_size": layout.window_size,
            "is_kv_source": plan.mode == CSA2Mode.FULL,
            "is_index_source": hasattr(attn, "index_wq_b"),
            "owns_compressor": attn.compressor is not None,
            "has_engram": layer.engram is not None,
        }

    def describe_layers(self) -> Dict[str, Any]:
        """Per-layer topology of *this* instance, for ``gates/layer_plan.py --diff``.

        One row per ``compress_ratios`` entry -- 43 for the released checkpoint,
        i.e. 40 decoder layers plus 3 MTP layers -- because that list is what
        both the reference and every ratio-keyed buffer in the backend are sized
        by. Each row is the full descriptor, plus:

        * ``constructed``: whether this target body built the layer. The three
          draft rows are ``False`` here: embedded DSpark constructs and audits
          its stages in a separate draft model, not in this target layer list.
          Their fields in this target-only report are config-derived.

        Every constructed layer is cross-checked against its descriptor row and
        a disagreement raises, so a passing dump means the modules and the
        reference-derived plan agree -- not merely that two readers of the same
        ``config.json`` agree.
        """
        pretrained_config = self.model_config.pretrained_config
        descriptors = pretrained_config.layer_descriptors
        # The inherited V4 path can append MTP layers. V4.1's embedded DSpark
        # owns a separate draft model; this report describes the target only.
        built = {
            idx: layer
            for idx, layer in enumerate(self.layers[: self.num_hidden_layers])
            if not self.disagg_context_only or idx < self.decoder_replay_split
        }

        rows: List[Dict[str, Any]] = []
        verified: set = set()
        problems: List[str] = []
        for descriptor in descriptors:
            row = descriptor.to_dump_dict()
            layer = built.get(descriptor.layer_idx)
            row["constructed"] = layer is not None
            if layer is not None:
                observed = self._observe_layer(layer, descriptor.layer_idx)
                for field, value in observed.items():
                    verified.add(field)
                    if row[field] != value:
                        problems.append(
                            f"layer {descriptor.layer_idx}: {field} "
                            f"descriptor={row[field]!r} module={value!r}"
                        )
            rows.append(row)

        if problems:
            raise ValueError(
                "constructed layers disagree with their config descriptors:\n  "
                + "\n  ".join(problems)
            )

        not_constructed = [d.layer_idx for d in descriptors if d.layer_idx not in built]
        if not_constructed:
            logger.warning(
                f"DeepSeek-V4.1 describe_layers: layers {not_constructed} are "
                "described from the config only -- this instance did not build "
                "them (draft stages are owned separately), so their fields "
                "in this target-only report are unverified."
            )
        return {
            "model": type(self).__name__,
            "variant": "v41",
            "num_hidden_layers": self.num_hidden_layers,
            "num_ratio_entries": len(descriptors),
            "num_constructed": len(built),
            "not_constructed": not_constructed,
            "verified_fields": sorted(verified),
            "layers": rows,
        }


# ---------------------------------------------------------------------------
# 6. Checkpoint layout
# ---------------------------------------------------------------------------

# Engram module renames. The checkpoint names the table `embed` and the fused
# projection `wkv`; TRT-LLM's Engram calls them `multi_head_embedding` and
# `kv_proj`. `q_weight`/`k_weight` are the two `[hc_mult, hidden]` norm weights,
# which the module holds as direct parameters.
_ENGRAM_SUBKEY_RENAME = {
    "embed": "multi_head_embedding",
    "wkv": "kv_proj",
    "q_weight": "query_norm_weight",
    "k_weight": "key_norm_weight",
}

# These weights belong to the multimodal wrapper.
_V41_DROP_PREFIXES = ("vision.", "aligner.")
_V41_DROP_KEYS = ("image_start", "image_end", "image_newline")

# Sub-trees whose `.weight`/`.scale` pair must NOT be dequantized:
#   - routed experts are packed MXFP4 (int8 pairs + a ue8m0 scale per 32 lanes),
#     consumed quantized by the MoE backend;
#   - each engram table (98 GB of fp8, or half that as MXFP4) stays quantized and
#     sharded (`ShardedFp8MultiHeadEmbedding` dequantizes per lookup).
_V41_NO_DEQUANT = (".ffn.experts.", ".engram.embed.")

_V41_FP8_BLOCK_SIZE = 32

# CSA2 Linear loaders expand block-32 scales without changing FP8 weight bytes.
_V41_NATIVE_FP8_STEM_TAILS = (
    ".attn.wq_a",
    ".attn.wq_b",
    ".attn.indexer.wq_b",
    ".attn.wkv",
    ".attn.wo_b",
)

# The fused grouped output and shared-expert GEMMs still require block-128 scales.
_V41_REQUANT_STEM_TAILS = (
    ".attn.wo_a",
    ".ffn.shared_experts.w1",
    ".ffn.shared_experts.w2",
    ".ffn.shared_experts.w3",
)

_E4M3_MAX = 448.0
# E4M3 subnormal error bound relative to a tile scaled to the format ceiling.
_E4M3_SUBNORMAL_FLOOR_EXP = -9
_V41_REQUANT_BLOCK = 128

# The load census maps flat checkpoint keys (hc_attn_fn) to parameters (hc_attn.fn).
_V41_FLAT_HC_STEMS = ("hc_attn", "hc_ffn", "hc_head")
_V41_FLAT_HC_ATTRS = ("fn", "base", "scale")

# Scale keys whose consumers register a sibling parameter rather than a submodule.
_V41_FLAT_SCALE_PARAMS = {
    "o_a_proj.weight_scale_inv": "o_a_proj_scale",
    "engram.kv_proj.scale": "engram.kv_proj.weight_scale",
}

# Resolve checkpoint components loaded into fused model modules.
_V41_FUSED_MODULES = {
    "gate_proj": "gate_up_proj",
    "up_proj": "gate_up_proj",
    "q_a_proj": "kv_a_proj_with_mqa",
}

# CSA2 owns attention sinks directly; coverage checks their registered leaf names.


def _v41_ignore_reason(
    key: str,
    *,
    keep_mtp_layers: int = 0,
    load_vision_bias: bool = False,
    context_only_split: int | None = None,
    context_only_precompute: bool = False,
) -> Optional[Tuple[str, str]]:
    """``(name pattern, why)`` if this raw checkpoint key is deliberately not loaded.

    One function decides, so the remap and the census cannot disagree about what
    was dropped -- a census that recomputes the drop rules separately from the
    code that applies them audits nothing.

    ``keep_mtp_layers`` is how many MTP layers the *model* built, not how many the
    checkpoint ships: V4's remap routes ``mtp.0.`` to ``model.layers.<n>.`` and has
    no route for the rest, so anything at or past the built count has no consumer
    and is counted as ignored rather than forwarded to be silently dropped.
    """
    if context_only_split is not None:
        reason = (
            "decoder layers and output head",
            "remote-tail context worker; decoder weights are owned by generation workers",
        )
        if key.startswith(("head.", "norm.", "mtp.", "lm_head.", "model.norm.")):
            return reason
        layer_key = key.removeprefix("model.")
        if layer_key.startswith("layers."):
            _, index, rest = layer_key.split(".", 2)
            if int(index) >= context_only_split:
                boundary_key = (
                    context_only_precompute
                    and int(index) == context_only_split
                    and (
                        rest in ("attn_norm.weight", "input_layernorm.weight")
                        or rest.startswith(
                            (
                                "attn.compressor.",
                                "attn.indexer.wk.",
                                "attn.indexer.k_norm.",
                                "self_attn.compressor.",
                                "self_attn.indexer.wk.",
                                "self_attn.indexer.k_norm.",
                            )
                        )
                    )
                )
                if not boundary_key:
                    return reason
    if key.startswith(_V41_DROP_PREFIXES):
        return (
            "vision.* | aligner.*",
            "vision tower and projector; owned by the multimodal wrapper",
        )
    if key in _V41_DROP_KEYS:
        return (
            "image_start | image_end | image_newline",
            "learned image separators; owned by the multimodal wrapper",
        )
    if key.endswith("ffn.gate.bias_vl") and not load_vision_bias:
        # Text-only gates do not allocate the image-selection bias.
        return (
            "layers.<i>.ffn.gate.bias_vl",
            "vision routing disabled; every token uses the text bias",
        )
    if key.startswith("mtp."):
        parts = key.split(".", 2)
        index = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else keep_mtp_layers
        if index >= keep_mtp_layers:
            return (
                "mtp.*" if keep_mtp_layers == 0 else f"mtp.<i>.* for i >= {keep_mtp_layers}",
                "not owned by the target layers; embedded DSpark loads its three "
                "stages in a separate, draft-local checkpoint pass",
            )
    return None


def _v41_tensor_shape(value: Any) -> Sequence[int]:
    """Shape of a loaded tensor or of a lazy safetensors slice."""
    return value.shape if hasattr(value, "shape") else value.get_shape()


def _v41_tensor_dtype(value: Any) -> str:
    """Dtype spelling of a loaded tensor or of a lazy safetensors slice."""
    return str(value.dtype) if hasattr(value, "dtype") else str(value.get_dtype())


def _v41_structural_key(key: str) -> str:
    """A forwarded key under the name the *model* would know it by.

    Three rewrites, all of them things V4's walk does rather than things V4.1
    changed: flat mHC names become structured ones, a block scale spelled as a
    sub-module of a bare ``nn.Parameter`` becomes its flat sibling, and a fused
    sub-module's name becomes the fused module's. Everything else is already a
    model name.

    Relocated leaf parameters (``_V41_RELOCATED_PARAMS``) are deliberately *not*
    rewritten here: their destination is not reachable by name at all, so
    ``_v41_load_coverage`` resolves them as attributes instead.
    """
    if ".self_attn." in key:
        prefix, tail = key.split(".self_attn.", 1)
        exact = {
            "q_a_layernorm.weight": "q_norm.weight",
            "kv_a_layernorm.weight": "kv_norm.weight",
            "indexer.k_norm.weight": "index_k_norm.weight",
        }
        heads = {
            "q_a_proj": "wq_a",
            "q_b_proj": "wq_b",
            "kv_a_proj_with_mqa": "wkv",
            "indexer.wq_b": "index_wq_b",
            "indexer.wk": "index_wk",
            "indexer.weights_proj": "index_weights_proj",
        }
        if tail in exact:
            return prefix + ".self_attn." + exact[tail]
        for old, new in heads.items():
            if tail.startswith(old + "."):
                tail = new + tail[len(old) :]
                break
        if tail.endswith(".weight_scale_inv") and not tail.startswith("o_a_proj."):
            tail = tail.removesuffix("weight_scale_inv") + "weight_scale"
        key = prefix + ".self_attn." + tail
    for attr in _V41_FLAT_HC_ATTRS:
        suffix = f"_{attr}"
        if key.endswith(suffix):
            head = key[: -len(suffix)]
            if head.rsplit(".", 1)[-1] in _V41_FLAT_HC_STEMS:
                return f"{head}.{attr}"
    for suffix, flat in _V41_FLAT_SCALE_PARAMS.items():
        if key.endswith(f".{suffix}"):
            return f"{key[: -len(suffix)]}{flat}"
    parts = key.split(".")
    if len(parts) > 1 and parts[-2] in _V41_FUSED_MODULES:
        parts[-2] = _V41_FUSED_MODULES[parts[-2]]
        return ".".join(parts)
    return key


def _v41_structural_targets(key: str) -> Tuple[str, ...]:
    """Exact leaf destinations of one checkpoint key."""
    return (_v41_structural_key(key),)


@dataclass
class DeepseekV41LoadCensus:
    """Account for every checkpoint tensor: consumed + ignored must equal total."""

    total: int = 0
    folded: int = 0
    forwarded: int = 0
    # Both halves of each requantized dense stem also count as forwarded tensors.
    requantized: int = 0
    checked: Dict[str, Tuple[int, DeepseekV41QuantLayout]] = field(default_factory=dict)
    ignored: Dict[Tuple[str, str], List[str]] = field(default_factory=dict)

    def ignore(self, key: str, reason: Tuple[str, str]) -> None:
        self.ignored.setdefault(reason, []).append(key)

    @property
    def ignored_count(self) -> int:
        return sum(len(names) for names in self.ignored.values())

    def check(self, role: str, layout: DeepseekV41QuantLayout) -> None:
        """Record that one (weight, scale) pair passed ``assert_weight_layout``."""
        seen, _ = self.checked.get(role, (0, layout))
        self.checked[role] = (seen + 1, layout)

    @property
    def checked_pairs(self) -> int:
        return sum(count for count, _ in self.checked.values())

    @property
    def consumed(self) -> int:
        """Folded into a dequantized weight, or forwarded under a model name."""
        return self.folded + self.forwarded

    def render(self, examples: int = 2) -> str:
        closes = self.consumed + self.ignored_count == self.total
        lines = [
            "DeepSeek-V4.1 checkpoint census:",
            f"  raw checkpoint tensors                    {self.total:>7}",
            f"  consumed                                  {self.consumed:>7}",
            f"    .scale folded into its weight           {self.folded:>7}",
            f"    forwarded under a model name            {self.forwarded:>7}",
            f"  deliberately ignored                      {self.ignored_count:>7}",
        ]
        lines.append(f"  dense FP8 stems requantized to 128x128      {self.requantized:>7}")
        for (pattern, reason), names in sorted(self.ignored.items()):
            lines.append(f"    {len(names):>7}  {pattern}")
            lines.append(f"              reason: {reason}")
            lines.append(f"              e.g.    {', '.join(sorted(names)[:examples])}")
        lines.append(
            f"  consumed + ignored == {self.total:<7}             {'OK' if closes else 'MISMATCH'}"
        )
        lines.append(f"  quantized (weight, scale) pairs checked    {self.checked_pairs:>7}")
        # Print the block each role was *held to*, because the number that decides
        # whether the experts were read as MXFP4 or as NVFP4 is the element extent,
        # and on disk it is invisible: MXFP4's 32-element block packs two nibbles
        # per byte and so derives 16 -- exactly NVFP4's block. A census that only
        # says "46412 pairs checked" cannot distinguish the two.
        for role, (count, layout) in sorted(self.checked.items()):
            lines.append(
                f"    {count:>7}  {role}: {layout.weight_dtype} in "
                f"{layout.element_block} element blocks, on disk "
                f"{layout.storage_dtype} {layout.stored_block}"
            )
        return "\n".join(lines)

    def verify(self) -> None:
        if self.consumed + self.ignored_count != self.total:
            raise ValueError(
                "DeepSeek-V4.1 load census does not close: "
                f"{self.consumed} consumed + {self.ignored_count} ignored != "
                f"{self.total} checkpoint tensors. Some tensor left the load path "
                "without a recorded reason.\n" + self.render()
            )


class _V41ForwardedWeights(dict):
    """The remapped weights, with their key namespace pinned at construction.

    The V4.1 subtree-loading pass hands this dict to
    ``ConsumableWeightsDict.take_ownership``, which wraps it and then *deletes*
    from it as modules consume their weights -- so by the time the walk is over
    there is nothing left to audit. Snapshotting the keys here, and recording the
    defaults the loader synthesizes afterwards, is what lets the audit run after
    the walk instead of having to instrument it.
    """

    def __init__(self, mapping: Dict[str, Any], census: DeepseekV41LoadCensus):
        super().__init__(mapping)
        self.census = census
        self.forwarded_keys = frozenset(self)
        self.synthesized_keys: set = set()

    def _record(self, key: str) -> None:
        if key not in self.forwarded_keys:
            self.synthesized_keys.add(key)

    def __setitem__(self, key: str, value: Any) -> None:
        self._record(key)
        super().__setitem__(key, value)

    def update(self, *args, **kwargs) -> None:
        other = dict(*args, **kwargs)
        for key in other:
            self._record(key)
        super().update(other)

    @property
    def all_keys(self) -> set:
        return set(self.forwarded_keys) | self.synthesized_keys


def _v41_split_compressor_target(structural: str, targets: set) -> str:
    """A lone wkv/wgate half of a pooling compressor feeds its fused wkv_gate."""
    for half in (".wkv.weight", ".wgate.weight"):
        if structural.endswith(".compressor" + half):
            fused = structural[: -len(half)] + ".wkv_gate.weight"
            if fused in targets:
                return fused
    return structural


def _v41_load_coverage(
    model: nn.Module, keys, *, skip_modules: Sequence[str] = ()
) -> Tuple[List[str], List[str]]:
    """``(keys no module would load, parameters no key would fill)``.

    Both directions are decided by name, against the modules that were actually
    built. A module exposing ``load_weights`` fuses several checkpoint tensors
    into its own parameters (``Linear`` stacking a TP shard, ``ConfigurableMoE``
    stacking 384 experts into ``w3_w1_weight``), so its subtree is matched by
    prefix; everything else has to name a parameter or buffer exactly. The root
    module is excluded -- it also has ``load_weights``, and accepting its prefix
    would accept every key and audit nothing.

    CSA2 owns its sink directly; the attention container is excluded from
    prefix acceptance so each forwarded attention key must reach a real leaf.
    """

    def included(name: str) -> bool:
        return not any(name == prefix or name.startswith(prefix + ".") for prefix in skip_modules)

    modules = {name: module for name, module in model.named_modules() if included(name)}
    consumers = {
        name
        for name, module in modules.items()
        if name and hasattr(module, "load_weights") and not isinstance(module, CSA2Attention)
    }
    parameters = {name: param for name, param in model.named_parameters() if included(name)}
    targets = set(parameters) | {name for name, _ in model.named_buffers() if included(name)}

    def enclosing(name: str) -> List[str]:
        parts = name.split(".")
        return [
            prefix
            for prefix in (".".join(parts[:i]) for i in range(len(parts) - 1, 0, -1))
            if prefix in consumers
        ]

    unexpected: List[str] = []
    fed: set = set()
    structural_keys: set = set()
    for key in keys:
        missing_target = False
        for structural in _v41_structural_targets(key):
            structural = _v41_split_compressor_target(structural, targets)
            structural_keys.add(structural)
            owners = enclosing(structural)
            fed.update(owners)
            missing_target |= structural not in targets and not owners
        if missing_target:
            unexpected.append(key)

    unfed = [
        name
        for name in parameters
        if name not in structural_keys and not any(owner in fed for owner in enclosing(name))
    ]
    return sorted(unexpected), sorted(unfed)


def _remap_deepseek_v41_checkpoint_keys(
    weights: Dict,
    num_hidden_layers: int,
    kv_lora_rank: int = 448,
    *,
    keep_mtp_layers: int = 0,
    load_vision_bias: bool = False,
    quantization_config: Optional[Dict[str, Any]] = None,
    context_only_split: int | None = None,
    context_only_precompute: bool = False,
    routed_moe_scale_names: Optional[Dict[int, str]] = None,
) -> _V41ForwardedWeights:
    """V4.1 checkpoint keys -> model parameter keys, with a census of both.

    A pre-pass over the raw keys followed by V4's remap, rather than a fork of
    it: the attention / FFN / MTP / compressor renames are identical, so the only
    V4.1-specific work is what the pre-pass does.

    1. **Preserve native FP8 pairs.** CSA2 Linear projections keep their
       checkpoint weights and block-32 scales. Only grouped ``wo_a`` and shared
       experts in ``_V41_REQUANT_STEM_TAILS`` need block-128 requantization for
       their current kernels. Routed experts and Engram retain their own policies.

    2. **Rename the engram sub-modules** (``embed``/``wkv``/``q_weight``/``k_weight``).
       V4's ``_rename_layer_subkey`` falls through with ``return rest`` for
       anything it does not recognize, so ``layers.N.engram.*`` reaches
       ``model.layers.N.engram.*`` unchanged once the leaf names are right --
       including ``.scale``, which the sharded table wants under that exact name.

    3. **Separate checkpoint ownership**: the text target excludes the vision
       tower and draft-only MTP heads. Embedded DSpark loads all three stages
       through its own remapper and coverage audit. What is excluded here is
       decided by ``_v41_ignore_reason`` alone, so every dropped tensor carries a
       name pattern and a reason into the returned census.

    4. **Check the quantized layouts while the scales are still here.** Every
       ``<stem>.weight`` with a ``<stem>.scale`` sibling goes through
       ``assert_weight_layout`` before anything is dequantized or dropped. This is
       the only point in the load where both halves of a quantized tensor are in
       hand, and it raises rather than warns: the routed experts are MXFP4 with an
       element block of 32, one scale per 16 *stored* int8 lanes, and reading that
       as NVFP4's block of 16 yields plausible weights and fluent, wrong text.

    Returns a ``_V41ForwardedWeights`` -- a plain dict of model-named tensors that
    also carries the census and remembers its own key namespace, so the loader can
    audit coverage after the module walk has drained it.
    """
    census = DeepseekV41LoadCensus(total=len(weights))

    # One pass to classify every raw key and to check every quantized layout.
    # Classification comes first so that an ignored subtree's `.scale` is never
    # checked against a role expectation that was never meant to cover it.
    dequant_stems = set()
    requant_stems = set()
    for key in weights:
        reason = _v41_ignore_reason(
            key,
            keep_mtp_layers=keep_mtp_layers,
            load_vision_bias=load_vision_bias,
            context_only_split=context_only_split,
            context_only_precompute=context_only_precompute,
        )
        if reason is not None:
            census.ignore(key, reason)
            continue
        if not key.endswith(".scale"):
            continue
        stem = key[: -len(".scale")]
        weight_key = f"{stem}.weight"
        if weight_key not in weights:
            continue
        layout = assert_weight_layout(
            weight_key,
            _v41_tensor_shape(weights[weight_key]),
            _v41_tensor_shape(weights[key]),
            storage_dtype=_v41_tensor_dtype(weights[weight_key]),
            quantization_config=quantization_config,
        )
        census.check(quant_role_for_weight_key(weight_key), layout)
        if any(marker in f".{key}" for marker in _V41_NO_DEQUANT):
            continue
        if stem.endswith((".engram.wkv", *_V41_NATIVE_FP8_STEM_TAILS)):
            continue
        if stem.endswith(_V41_REQUANT_STEM_TAILS):
            requant_stems.add(stem)
        else:
            dequant_stems.add(stem)

    # Convert each weight/scale pair once, releasing it after both keys are emitted.
    requant_pairs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _requant_half(stem: str, want_scale: bool) -> torch.Tensor:
        pair = requant_pairs.pop(stem, None)
        if pair is None:
            pair = _requantize_dense_stem(weights[f"{stem}.weight"], weights[f"{stem}.scale"])
            requant_pairs[stem] = pair
            census.requantized += 1
        return pair[1] if want_scale else pair[0]

    pre: Dict[str, torch.Tensor] = {}
    for key in weights:
        if (
            _v41_ignore_reason(
                key,
                keep_mtp_layers=keep_mtp_layers,
                load_vision_bias=load_vision_bias,
                context_only_split=context_only_split,
                context_only_precompute=context_only_precompute,
            )
            is not None
        ):
            continue

        value = weights[key]
        stem = key.rsplit(".", 1)[0]
        if stem in dequant_stems:
            if key.endswith(".scale"):
                census.folded += 1
                continue
            value = _dequantize_block32(value, weights[f"{stem}.scale"])
        elif stem in requant_stems:
            # Both halves are replaced, so each raw key still maps to exactly one
            # `pre` entry and nothing is folded. The `.scale` is emitted under its
            # checkpoint name and V4's remap renames it to `weight_scale_inv`
            # (`_rename_deepseek_v4_attn_subkey`, `_rename_deepseek_v4_ffn_subkey`)
            # -- which is why the requant allow-list only names stems under `attn.`
            # and `ffn.`, the two subtrees that rename actually reaches.
            value = _requant_half(stem, want_scale=key.endswith(".scale"))

        # The shared remapper views MXFP4 expert storage and fuses compressor
        # tensors. Materialize retained slices only, after ownership filtering.
        if not isinstance(value, torch.Tensor):
            value = value[:]
        pre[_rename_deepseek_v41_engram_key(key)] = value

    if requant_pairs:
        # Every requantized stem has exactly a `.weight` and a `.scale` in the
        # checkpoint (that pairing is what put it in `requant_stems`), so both
        # halves must have been drawn. A leftover means one half was ignored or
        # renamed out from under the other, which would leave a Linear holding a
        # scale for a weight it never received.
        raise ValueError(
            "DeepSeek-V4.1 requantization left one half of "
            f"{len(requant_pairs)} stem(s) unconsumed, e.g. "
            f"{', '.join(sorted(requant_pairs)[:3])}"
        )

    # `_rename_deepseek_v41_engram_key` renames one leaf, so it is injective and
    # `len(pre)` is exactly the number of raw keys that were forwarded.
    census.forwarded = len(pre)
    census.verify()
    logger.info(census.render())

    return _V41ForwardedWeights(
        _remap_deepseek_v4_checkpoint_keys(
            pre,
            num_hidden_layers=num_hidden_layers,
            kv_lora_rank=kv_lora_rank,
            routed_moe_scale_names=routed_moe_scale_names,
        ),
        census=census,
    )


def _rename_deepseek_v41_engram_key(key: str) -> str:
    """``layers.N.engram.<leaf>...`` -> TRT-LLM's engram sub-module names."""
    marker = ".engram."
    idx = key.find(marker)
    if idx < 0:
        return key
    head = key[: idx + len(marker)]
    rest = key[idx + len(marker) :]
    leaf, sep, tail = rest.partition(".")
    new_leaf = _ENGRAM_SUBKEY_RENAME.get(leaf, leaf)
    return f"{head}{new_leaf}{sep}{tail}" if sep else f"{head}{new_leaf}"


def _dequantize_block32(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """fp8 e4m3 + ue8m0 block scales -> bf16, on the GPU, back on the host.

    ``weight_dequant`` is a Triton kernel and needs both operands resident, so
    the tensor makes a round trip. Returning to the host rather than leaving the
    result on the device is deliberate: the loader's own TP split copies each
    shard to the GPU anyway, and holding all ~13 GiB of dequantized dense
    weights on the device at once -- on top of the shard being built -- would
    compete with the model's own allocation for no benefit.
    """
    x = weight[:] if not isinstance(weight, torch.Tensor) else weight
    s = scale[:] if not isinstance(scale, torch.Tensor) else scale
    y = weight_dequant(
        x.contiguous().cuda(),
        s.float().contiguous().cuda(),
        block_size=_V41_FP8_BLOCK_SIZE,
    )
    return y.to(torch.bfloat16).cpu()


def _pow2_tile_scale(amax: torch.Tensor) -> torch.Tensor:
    """Per-tile multiplier ``S = 2**ceil(log2(amax / 448))``, one per 128x128 tile.

    Power-of-two rescaling preserves E4M3 values that stay in the normal range
    and avoids overflow. Smaller values can lose precision or underflow to zero.
    """
    ratio = amax / _E4M3_MAX
    # An all-zero tile has amax == 0, and log2(0) -> -inf -> ceil -> -inf ->
    # exp2 -> 0.0: finite at every step, no NaN, but a zero scale would make the
    # reconstruction 0/0. Give it S = 1 instead: any positive scale reproduces zero
    # exactly, and 1.0 keeps the emitted scale tensor readable.
    #
    # Written with `where` rather than boolean-mask assignment because the census
    # tests audit the whole load path on `meta` tensors, and masked indexing needs
    # `nonzero()`, which meta has no data-independent implementation for.
    return torch.where(
        ratio > 0,
        torch.exp2(torch.ceil(torch.log2(ratio))),
        torch.ones_like(ratio),
    )


def _requantize_block128(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """A bf16 dense weight -> ``(fp8_e4m3, fp32 128x128 block scales)``.

    Paired with ``_dequantize_block32``: that reads V4.1's on-disk 32x32 ue8m0
    layout, this writes the 128x128 layout ``Linear``'s ``FP8_BLOCK_SCALES`` path
    already implements. The emitted scale is the **multiplier** -- ``w ~= q * S`` --
    matching what ``linear.py`` stores under the (misleadingly named)
    ``weight_scale_inv``.

    For UE8M0-scaled E4M3 checkpoint values, rescaling is exact in the normal
    range; subnormal rounding or underflow has error at most ``S * 2**-9``.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got shape {tuple(weight.shape)}")
    block = _V41_REQUANT_BLOCK
    m, n = weight.shape
    tiles_m = (m + block - 1) // block
    tiles_n = (n + block - 1) // block
    w = weight.float()
    pad_m, pad_n = tiles_m * block - m, tiles_n * block - n
    if pad_m or pad_n:
        # Zero padding cannot raise a tile's amax, so the padded tile's scale is
        # the same one the real elements would have produced on their own.
        w = torch.nn.functional.pad(w, (0, pad_n, 0, pad_m))
    amax = w.reshape(tiles_m, block, tiles_n, block).abs().amax(dim=(1, 3))
    scale = _pow2_tile_scale(amax)
    expanded = scale.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)
    q = (w / expanded)[:m, :n].to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def _requantize_dense_stem(
    weight: torch.Tensor, scale: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """V4.1's on-disk 32x32 fp8 pair -> the 128x128 fp8 pair ``Linear`` expects.

    Dequantize-then-requantize rather than a direct 32 -> 128 scale merge: the merge
    would still have to re-round every element that its 32-block's scale placed above
    the coarser tile's ceiling, so it is the same arithmetic with a hand-rolled
    kernel in the middle. ``_dequantize_block32`` already runs on the GPU and returns
    to the host; the requantization runs on whatever device it is handed.
    """
    return _requantize_block128(_dequantize_block32(weight, scale))


class DeepseekV41WeightLoader(DeepseekV4WeightLoader):
    """V4's loader, plus the three load-time audits V4.1's checkpoint needs.

    * **Layout** -- every quantized tensor's on-disk block extent is checked
      against its role before anything is dequantized, and a mismatch raises.
      V4.1 ships three different quantized layouts under one
      ``quantization_config`` (routed experts MXFP4 element block 1x32 stored
      1x16, the Engram tables fp8 e4m3 1x32 or MXFP4 like the experts, everything
      else fp8 e4m3 32x32),
      and ``weight_block_size`` in the config describes only the third.
    * **Census** -- ``consumed + deliberately_ignored`` must equal the number of
      tensors the checkpoint shipped, every ignored group with a name pattern and
      a reason. See ``DeepseekV41LoadCensus``.
    * **Coverage** -- after the module walk, every forwarded key must have had a
      consumer and every parameter a source. V4's walk visits modules and asks
      for their weights, so a key nothing asks for is dropped in silence: a
      rename that misses becomes a zero-initialized projection, not an error.

    All three raise. A warning is worse than nothing at 475 GiB and 96085
    tensors, where the log has long scrolled past by the time the output is wrong.
    """

    def __init__(self, model, is_draft_model: bool = False):
        super().__init__(model, is_draft_model=is_draft_model)
        self.census: Optional[DeepseekV41LoadCensus] = None
        self._forwarded: Optional[_V41ForwardedWeights] = None

    def remap_checkpoint_keys(
        self,
        weights: Dict,
        *,
        num_hidden_layers: int,
        kv_lora_rank: int = 448,
        routed_moe_scale_names: Optional[Dict[int, str]] = None,
    ) -> _V41ForwardedWeights:
        """Remap checkpoint keys before the V4.1 attention-subtree load.

        Bound rather than static because the census needs two things only the
        loader knows: the checkpoint's ``quantization_config`` (which layout the
        dense role expects) and how many MTP layers the model actually built.
        """
        pretrained = self.model_config.pretrained_config
        text = getattr(pretrained, "text_config", pretrained)
        # What the *model* built, not what the checkpoint ships: V4's remap only
        # routes `mtp.0.`, so one is the ceiling even if more were constructed.
        built = len(getattr(getattr(self.model, "model", None), "layers", ()))
        if routed_moe_scale_names is None:
            routed_moe_scale_names = self._build_routed_moe_scale_names()
        forwarded = _remap_deepseek_v41_checkpoint_keys(
            weights,
            num_hidden_layers=num_hidden_layers,
            kv_lora_rank=kv_lora_rank,
            keep_mtp_layers=min(1, max(0, built - int(num_hidden_layers))),
            load_vision_bias=bool(getattr(text, "use_vision_bias", False)),
            quantization_config=getattr(text, "quantization_config", None),
            context_only_split=(
                self.model.model.decoder_replay_split
                if getattr(self.model.model, "disagg_context_only", False)
                else None
            ),
            context_only_precompute=getattr(self.model.model, "ced_kv_precompute", False),
            routed_moe_scale_names=routed_moe_scale_names,
        )
        self.census = forwarded.census
        self._forwarded = forwarded
        return forwarded

    def _stage_partial_raw_pairs(self, weights: Dict) -> Dict:
        """Stage lone halves of V4.1 requant / Engram stems across partial buckets."""
        pretrained = self.model_config.pretrained_config
        text = getattr(pretrained, "text_config", pretrained)
        built = len(getattr(getattr(self.model, "model", None), "layers", ()))
        keep_mtp_layers = min(1, max(0, built - int(self.config.num_hidden_layers)))
        load_vision_bias = bool(getattr(text, "use_vision_bias", False))
        context_only_split = (
            self.model.model.decoder_replay_split
            if getattr(getattr(self.model, "model", None), "disagg_context_only", False)
            else None
        )
        context_only_precompute = getattr(
            getattr(self.model, "model", None), "ced_kv_precompute", False
        )
        staged = self.model.__dict__.setdefault("_v41_partial_raw_staging", {})
        paired_tails = (*_V41_REQUANT_STEM_TAILS, ".engram.wkv", ".engram.embed")
        merged: Dict[str, Any] = {}
        for key, value in weights.items():
            if (
                _v41_ignore_reason(
                    key,
                    keep_mtp_layers=keep_mtp_layers,
                    load_vision_bias=load_vision_bias,
                    context_only_split=context_only_split,
                    context_only_precompute=context_only_precompute,
                )
                is not None
            ):
                merged[key] = value
                continue
            suffix = (
                ".weight"
                if key.endswith(".weight")
                else (".scale" if key.endswith(".scale") else None)
            )
            if suffix is None:
                merged[key] = value
                continue
            stem = key[: -len(suffix)]
            if not stem.endswith(paired_tails):
                merged[key] = value
                continue
            partner_key = f"{stem}{'.scale' if suffix == '.weight' else '.weight'}"
            if partner_key in weights:
                merged[key] = value
                staged.pop(key, None)
            elif partner_key in staged:
                merged[key] = value
                merged[partner_key] = staged.pop(partner_key)
            else:
                tensor = value if isinstance(value, torch.Tensor) else value[:]
                staged[key] = tensor.detach().to(device="cpu", copy=True)
        return merged

    def _load_weights_impl(
        self,
        weights: Dict,
        skip_modules: Sequence[str] = (),
        allow_partial_loading: bool = False,
    ) -> None:
        """Load CSA2 subtrees locally, then reuse V4's walk for other modules."""
        if _has_raw_deepseek_v4_keys(weights):
            raw_input = self._stage_partial_raw_pairs(weights) if allow_partial_loading else weights
            if allow_partial_loading and not raw_input:
                return
            remapped = self.remap_checkpoint_keys(
                raw_input,
                num_hidden_layers=self.config.num_hidden_layers,
                kv_lora_rank=self.config.kv_lora_rank,
            )
            weights = ConsumableWeightsDict.take_ownership(weights, remapped)
        elif getattr(getattr(self.model, "model", None), "disagg_context_only", False):
            # HF-style names already match the module loader. Apply ownership
            # before reading values, including the partially retained boundary.
            census = DeepseekV41LoadCensus(total=len(weights))
            retained = {}
            for key in weights:
                reason = _v41_ignore_reason(
                    key,
                    context_only_split=self.model.model.decoder_replay_split,
                    context_only_precompute=self.model.model.ced_kv_precompute,
                )
                if reason is not None:
                    census.ignore(key, reason)
                else:
                    value = weights[key]
                    retained[key] = value if isinstance(value, torch.Tensor) else value[:]
            census.forwarded = len(retained)
            census.verify()
            self.census = census
            self._forwarded = _V41ForwardedWeights(retained, census)
            weights = ConsumableWeightsDict.take_ownership(weights, self._forwarded)
        attention_subtrees = []
        attn_staging = (
            self.model.__dict__.setdefault("_v41_partial_attn_staging", {})
            if allow_partial_loading
            else None
        )
        for name, module in self.model.named_modules():
            if name.startswith("draft_model") or any(skip in name for skip in skip_modules):
                continue
            if not isinstance(module, DeepseekV41Attention):
                continue
            prefix = name + "."
            selected = {
                key[len(prefix) :]: value
                for key, value in weights.items()
                if key.startswith(prefix)
            }
            if allow_partial_loading:
                attention_subtrees.append(name)
                if not selected:
                    continue
                bucket = attn_staging.setdefault(name, {})
                for sub_key, val in selected.items():
                    t = val if isinstance(val, torch.Tensor) else val[:]
                    bucket[sub_key] = t.detach().to(device="cpu", copy=True)
                # If a pooling compressor's wkv/wgate halves arrived in separate raw buckets,
                # fuse them into wkv_gate.weight once both halves are present in staging.
                for comp_prefix in ("compressor", "indexer.compressor"):
                    wkv_k, wgate_k = f"{comp_prefix}.wkv.weight", f"{comp_prefix}.wgate.weight"
                    if wkv_k in bucket and wgate_k in bucket:
                        bucket[f"{comp_prefix}.wkv_gate.weight"] = torch.cat(
                            [bucket.pop(wkv_k), bucket.pop(wgate_k)], dim=0
                        )
                if isinstance(weights, ConsumableWeightsDict):
                    weights.mark_consumed(name)
                if not module.missing_checkpoint_keys(bucket):
                    ready = attn_staging.pop(name)
                    module.load_weights([ready])
                    del ready
                continue
            module.load_weights([selected])
            del selected
            if isinstance(weights, ConsumableWeightsDict):
                weights.mark_consumed(name)
            attention_subtrees.append(name)
        if allow_partial_loading:
            return super()._load_weights_impl(
                weights,
                skip_modules=[*skip_modules, *attention_subtrees],
                allow_partial_loading=True,
            )
        return super()._load_weights_impl(
            weights, skip_modules=[*skip_modules, *attention_subtrees]
        )

    def load_weights(
        self,
        weights: Dict,
        skip_modules: List[str] = [],
        allow_partial_loading: bool = False,
    ) -> None:
        """Load DeepSeek-V4.1 weights and verify checkpoint key coverage.

        Args:
            weights: Mapping of raw or HF-style checkpoint keys to tensors or slices.
            skip_modules: Substring patterns for module paths to skip.
            allow_partial_loading: Allow incremental refit buckets; split requant pairs
                and split CSA2 attention subtrees are staged across buckets until complete.
        """
        if not allow_partial_loading:
            for module in self.model.modules():
                if isinstance(module, DeepseekV41Engram):
                    module._gate_norm_product = None
        result = super().load_weights(
            weights, skip_modules=skip_modules, allow_partial_loading=allow_partial_loading
        )
        self.assert_load_complete(allow_partial_loading=allow_partial_loading)
        return result

    def assert_load_complete(self, allow_partial_loading: bool = False) -> None:
        """Raise unless every forwarded key had a consumer and every parameter a source.

        Full-model HF-style loads skip the remap and have no census to audit.
        Context-only HF-style loads audit their filtered parameter ownership.
        Under ``allow_partial_loading=True``, untouched parameters (``unfed``) are
        permitted while unexpected keys still raise.
        """
        if self._forwarded is None:
            return
        unexpected, unfed = _v41_load_coverage(
            self.model, self._forwarded.all_keys, skip_modules=("draft_model",)
        )
        if allow_partial_loading:
            unfed = []
        if not unexpected and not unfed:
            if allow_partial_loading:
                logger.debug(
                    "DeepSeek-V4.1 partial bucket: %d keys consumed; "
                    "parameter coverage not checked.",
                    len(self._forwarded.forwarded_keys),
                )
                return
            logger.info(
                "DeepSeek-V4.1 load coverage: "
                f"{len(self._forwarded.forwarded_keys)} forwarded + "
                f"{len(self._forwarded.synthesized_keys)} synthesized keys all had a "
                "consumer; every model parameter had a source."
            )
            # The census is rendered on the way out as well as on the way to a
            # raise: "every tensor is accounted for" is a claim a reader has to be
            # able to check, and a 475 GiB load is not something anyone reruns to
            # find out where the count went.
            if self.census is not None:
                logger.info("\n" + self.census.render())
            return
        detail = []
        if unexpected:
            detail.append(
                f"{len(unexpected)} checkpoint tensor(s) no module would load, "
                f"e.g. {unexpected[:8]}"
            )
        if unfed:
            detail.append(
                f"{len(unfed)} model parameter(s) no checkpoint tensor would fill, e.g. {unfed[:8]}"
            )
        raise ValueError(
            "DeepSeek-V4.1 weight load is incomplete: "
            + "; ".join(detail)
            + ".\n"
            + (self.census.render() if self.census is not None else "")
        )


def _candidate_inert_up_to_positions(topk_blocks: int, block_size: int, ratio: int = 1) -> int:
    return topk_blocks * block_size * max(1, ratio)


def _candidate_source_ratio(text: PretrainedConfig, candidate_source: int) -> int:
    """The compress ratio of the layer that publishes level one, defaulting to 1.

    Level one counts *compressed* positions, so the length it stays inert up to
    scales with the source layer's pooling factor. The release's source is layer
    20, in the ratio-1 band, where compressed and raw lengths coincide -- so this
    returns 1 there and the bound is unchanged. A config that moved the source
    into the pooled band would otherwise be refused at half the length it is
    actually exact to.
    """
    ratios = getattr(text, "compress_ratios", None)
    if not ratios or not 0 <= candidate_source < len(ratios):
        return 1
    return max(1, int(ratios[candidate_source]))


def _validate_candidate_prefilter(model_config: ModelConfig[PretrainedConfig]) -> None:
    """Check candidate-consumer support and enforce the context limit without prefiltering.

    V4.1 runs a two-level selection: layer ``candidate_source_layer_id`` (20 in the
    release) publishes the top ``candidate_topk_blocks`` blocks of
    ``candidate_block_size`` positions each, and every *later* index source masks
    its own scores with that set before taking its top-k.

    Skipping it is exact only while the mask covers everything a consumer could
    have selected anyway, i.e. while a sequence has no more candidate positions
    than ``candidate_topk_blocks * candidate_block_size`` (16384 in the release).
    Past that the reference scores a strict subset of what we score, so our top-k
    can contain positions the reference excluded -- a silent accuracy loss that
    grows with length and is invisible in any short-context test.

    Hence a refusal at construction rather than a warning at the first long
    request: the check is on the configured ceiling, so a run either cannot start
    or is provably in the inert regime for its whole life. ``max_seq_len`` unset
    means the caller has not committed to a ceiling, and the model's own
    ``max_position_embeddings`` (1 Mi) is far past the threshold, so that is
    refused too rather than assumed short.
    """
    sparse_config = model_config.sparse_attention_config
    if sparse_config is None:
        return

    pretrained = model_config.pretrained_config
    # The lowered layout is the candidate plan the indexer actually uses.
    layout = sparse_config.to_sparse_params(pretrained_config=pretrained).layout
    if layout.candidate_source_layer_id is not None:
        if any(layout.layer(i).consumes_candidates for i in layout.index_source_layer_ids):
            from ..attention.backends.sparse.csa2.indexer import candidate_consumer_requirement

            missing = candidate_consumer_requirement(
                layout.index_heads, layout.index_head_dim, layout.candidate_block_size
            )
            if missing is not None:
                raise ValueError(
                    f"DeepSeek-V4.1 checkpoints with CSA2 candidate-consumer layers require {missing}."
                )
        return

    text = getattr(pretrained, "text_config", pretrained)
    candidate_source = getattr(text, "candidate_source_layer_id", None)
    if candidate_source is None:
        return

    blocks = int(getattr(text, "candidate_topk_blocks", 0) or 0)
    block_size = int(getattr(text, "candidate_block_size", 0) or 0)
    if blocks <= 0 or block_size <= 0:
        return
    # Not the bare `blocks * block_size` product: the bound is on *compressed*
    # positions, so a pooled candidate source is inert to a proportionally longer
    # raw sequence. Identity at the release's ratio-1 source (2048 * 8 = 16384).
    inert_up_to = _candidate_inert_up_to_positions(
        blocks, block_size, _candidate_source_ratio(text, int(candidate_source))
    )

    max_seq_len = model_config.max_seq_len
    if max_seq_len is not None and int(max_seq_len) <= inert_up_to:
        return
    configured = "unset" if max_seq_len is None else f"{int(max_seq_len)}"
    raise ValueError(
        "DeepSeek-V4.1's two-level candidate prefilter is not wired up for this "
        f"configuration, so this model is only exact up to max_seq_len={inert_up_to} "
        f"(candidate_topk_blocks={blocks} x candidate_block_size={block_size}); "
        f"got max_seq_len={configured}. Above that length, layer "
        f"{int(candidate_source)} would restrict which positions the later index "
        "sources may choose; skipping it silently widens their candidate set. "
        f"Set max_seq_len <= {inert_up_to} explicitly, or check that the sparse "
        "attention config forwards candidate_source_layer_id / "
        "candidate_topk_blocks / candidate_block_size into CSA2Params.layout -- the "
        "Indexer reads them from there, and this refusal only fires when it will "
        "not see them."
    )


class _OmittedContextDecoder(nn.Module):
    """Keep layer indices stable without retaining any decoder parameters."""

    def forward(self, *args: object, **kwargs: object) -> torch.Tensor:
        raise RuntimeError("Decoder execution is unavailable on a context-only worker")


class _ContextOnlyLogitsProcessor(nn.Module):
    """Supply sampler storage for context handoffs, which carry no output token."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: nn.Module,
        attn_metadata: CSA2TrtllmMetadata,
        return_context_logits: bool = False,
    ) -> torch.Tensor:
        if return_context_logits:
            raise ValueError("Context decoder skipping does not support context logits")
        batch_size = attn_metadata.seq_lens_cuda.numel()
        return hidden_states.new_zeros((batch_size, self.vocab_size), dtype=torch.float32)


@register_auto_model("DeepseekV41ForCausalLM")
class DeepseekV41ForCausalLM(DeepseekV4ForCausalLM):
    """DeepSeek-V4.1.

    The target keeps its lagged mHC stream separate from the optional embedded
    DSpark drafter, which loads all three heterogeneous MTP stages separately.

    Remaining limitations:

    * **Other speculative modes.** Ordinary MTP and external draft modes are
      rejected; only the embedded DSpark construction is wired for V4.1.
    * **Vision.** Image encoding is owned by the multimodal wrapper.
    * **Engram WKV.** Native MXFP8 is always enabled; dense attention
      and shared experts always use FP8.
    """

    model_specific_llm_args = frozenset({"engram_config"})
    model: DeepseekV41Model
    model_cls = DeepseekV41Model
    weight_loader_cls = DeepseekV41WeightLoader
    # Not validated with prompt_embeds, with or without Engram.
    supports_prompt_embeds = False
    target_only_extra_attrs = (*DeepseekV4ForCausalLM.target_only_extra_attrs, MOE_DECODE_OPTIONS)

    @property
    def runtime_hooks(self) -> RuntimeHooks:
        """Enable steady staging on SM100/SM103 and share tuned tactics across ranks."""
        return replace(
            super().runtime_hooks,
            steady_decode_prepare=is_blackwell_datacenter(),
            merge_tuned_tactics_across_ranks=True,
        )

    def __pp_init__(self) -> None:
        super().__pp_init__()
        self.model_config.extra_attrs.pop("csa2_context_swa_layer_limit", None)
        if not self.model.disagg_context_only:
            return
        # ModelLoader constructs under MetaInitMode and materializes only after
        # this hook, just as for PP pruning. Decoder tensors never reach the GPU
        # or the checkpoint loader on a context-only worker.
        split = self.model.decoder_replay_split
        for index in range(split, len(self.model.layers)):
            layer = self.model.layers[index]
            if index == split and self.model.ced_kv_precompute:
                for name in list(layer._modules):
                    if name not in ("input_layernorm", "self_attn"):
                        delattr(layer, name)
                layer.engram = None
                attention = layer.self_attn
                for name in list(attention._modules):
                    if name not in (
                        "compressor",
                        "index_wk",
                        "index_k_norm",
                        "rotary_emb",
                        "backend",
                    ):
                        delattr(attention, name)
                for name in list(attention._parameters):
                    delattr(attention, name)
                for name in list(attention._buffers):
                    delattr(attention, name)
            else:
                self.model.layers[index] = _OmittedContextDecoder()
        self.model.norm = _OmittedContextDecoder()
        num_embeddings = self.lm_head.num_embeddings
        self.lm_head = _OmittedContextDecoder()
        # Token-range validation needs vocabulary metadata, not output weights.
        self.lm_head.num_embeddings = num_embeddings
        self.epilogue = [self.lm_head]
        self.logits_processor = _ContextOnlyLogitsProcessor(self.config.vocab_size)
        # Publish the validated execution boundary only after pruning. The
        # cache allocator and its estimator consume the same derived state;
        # neither may infer a different boundary from checkpoint layer counts.
        self.model_config.extra_attrs["csa2_context_swa_layer_limit"] = split
        logger.info(
            "DeepSeek-V4.1 context-only weight loading: omitted decoder layers "
            f"{split}-{self.config.num_hidden_layers - 1} and output head; "
            f"retained boundary GLOBAL KV projections={self.model.ced_kv_precompute}."
        )

    def _post_load_decoder_layers(self) -> nn.ModuleList:
        end = (
            self.model.decoder_replay_split
            if self.model.disagg_context_only
            else self.config.num_hidden_layers
        )
        return self.model.layers[:end]

    def _clear_partial_staging(self) -> None:
        super()._clear_partial_staging()
        for attr in ("_v41_partial_raw_staging", "_v41_partial_attn_staging"):
            staged = self.__dict__.get(attr)
            if staged:
                staged.clear()

    def post_load_weights(self):
        raw_staged = self.__dict__.get("_v41_partial_raw_staging")
        attn_staged = self.__dict__.get("_v41_partial_attn_staging")
        moe_staged = self.__dict__.get("_v4_partial_moe_staging")
        leftover: list[str] = []
        if raw_staged:
            leftover.extend(f"raw:{k}" for k in sorted(raw_staged))
        if attn_staged:
            leftover.extend(f"attn:{k}" for k in sorted(attn_staged))
        if moe_staged:
            leftover.extend(f"moe:{k}" for k in sorted(moe_staged))
        if leftover:
            self._clear_partial_staging()
            raise ValueError(
                "DeepSeek-V4.1 partial weight update finished with incomplete staged "
                f"weights: {leftover[:8]}"
            )
        super().post_load_weights()
        # Cross-layer deferral of hc_ffn.post_mapping into the next layer's fused lagged
        # entry (mHC.fused_hc_lagged): one fewer kernel per layer at decode. An engram entry and
        # the replay boundaries materialize the state themselves. Except in a context-only model,
        # the final layer defers into the fused stream close (DeepseekV41Model._fused_final_close),
        # which materializes the state itself where it does not apply. TRTLLM_V41_MHC_DEFER=0
        # turns deferral off for A/B.
        defer_ok = os.environ.get("TRTLLM_V41_MHC_DEFER", "1").lower() not in ("0", "false")
        defer_ok = defer_ok and not self.model_config.mapping.has_pp()
        layers = self._post_load_decoder_layers()
        # The NVFP4 MoEs consume their input as fp4_quantize(x, fc31_input_scale) writes it,
        # which the FFN boundary can produce alongside the BF16 router input. An AWQ/ARC
        # pre-quant scale must apply before that quantization, so those MoEs take BF16.
        nvfp4_moe = self.model_config.moe_backend in ("CUTEDSL", "TRTLLM")
        mapping = self.model_config.mapping
        replicated = getattr(mapping, "moe_replica_size", 1) == 3
        refit = replicated and bool(layers) and layers[0]._replica_workspace is not None
        from contextlib import nullcontext

        from ..distributed.communicator import replica_setup

        # Admission is a cold-path decision. Keep the graph's deferral and
        # projection flags on refit, even if the process environment changed.
        with (
            replica_setup(mapping, "decoder layers") if replicated and not refit else nullcontext()
        ):
            for idx, layer in enumerate(() if refit else layers):
                layer._moe_nvfp4_input = (
                    nvfp4_moe
                    and layer.mlp.experts.has_nvfp4
                    and getattr(layer.mlp.experts.backend, "fc31_act_scale", None) is None
                )
                layer._shared_fp8_1x128 = layer._moe_nvfp4_input and _shared_expert_takes_fp8_1x128(
                    layer.mlp
                )
                layer._v41_defer_post_mapping = defer_ok and (
                    idx + 1 < len(layers) or not self.model.disagg_context_only
                )
                layer._v41_is_last_layer = idx + 1 == len(layers)
                layer._v41_next_engram = (
                    layer._v41_defer_post_mapping
                    and idx + 1 < len(layers)
                    and layers[idx + 1].engram is not None
                )
                layer._v41_next_consumes_folded_moe = layer._v41_defer_post_mapping and (
                    (idx + 1 < len(layers) and layers[idx + 1].engram is None)
                    or (layer._v41_is_last_layer and self.model_config.mapping.enable_attention_dp)
                )
                if not replicated:
                    layer._mhc_fused_allreduce()
        if replicated and not refit:
            from ..modules.mhc.mhc_lowm import force_mhc_deterministic, validate_replica_transport

            with replica_setup(mapping, "V1 prerequisites"):
                validate_replica_transport(
                    mapping, self.model_config.allreduce_strategy, require_mnnvl=True
                )
                spec = self.model_config.spec_config
                if (
                    not defer_ok
                    or force_mhc_deterministic()
                    or is_in_breakable_cuda_graph()
                    or self.model.disagg_context_only
                    or spec is None
                    or not spec.spec_dec_mode.is_dspark()
                    or spec.max_draft_len != 5
                    or not layers
                    or any(
                        layer.hidden_size != 5120
                        or not layer._moe_nvfp4_input
                        or not layer._moe_supports_unfinalized()
                        for layer in layers
                    )
                ):
                    raise ValueError(
                        "MoE replicas require Flash NVFP4, TP8 MNNVL, deferred mHC and DSpark K=5"
                    )
            with replica_setup(mapping, "TP Lamport"):
                for layer in layers:
                    if not getattr(layer._mhc_fused_allreduce(), "mnnvl", False):
                        raise ValueError("MoE replicas require a TP8 MNNVL workspace")

                # Finish all TP probes before the local scale allocations. A failed
                # conversion must reach the session vote before multicast or Engram.
                from ..attention.backends.sparse.csa2.sm103_support import sm103_ob_supported
                from ..modules.low_m_gemm import mxfp8_linear_scale

                for layer in layers:
                    linear = layer.self_attn.o_b_proj
                    if (
                        linear.weight.dtype == torch.float8_e4m3fn
                        and linear.weight.shape == (5120, 1024)
                        and linear.weight_scale.dim() == 1
                        and sm103_ob_supported(linear.weight.device)
                    ):
                        mxfp8_linear_scale(linear)
            workspace = ReplicaLamportWorkspace(mapping)
            for layer in layers:
                layer._replica_workspace = workspace
        if refit:
            from ..utils import unswizzle_sf

            # Captured O-B kernels keep the original address across refits.
            with torch.inference_mode():
                for layer in layers:
                    linear = layer.self_attn.o_b_proj
                    cached = getattr(linear, "_lowm_scale_lin", None)
                    if cached is None or linear.weight_scale.dim() != 1:
                        continue
                    n, k = linear.weight.shape
                    updated = unswizzle_sf(linear.weight_scale, n, k, 32)[:n, : k // 32]
                    if (cached.shape, cached.dtype, cached.device) != (
                        updated.shape,
                        updated.dtype,
                        updated.device,
                    ):
                        raise ValueError("Replica O-B scale layout changed during refit")
                    cached.copy_(updated)
        self._prepare_engram_adp_exchange()
        self._prepare_engram_ep2_p2p()
        self._prepare_engram_ll_allgather()

    def _prepare_engram_ep2_p2p(self) -> None:
        """Probe EP=2 NVLink-5 P2P capability and assert cross-rank consistency at startup."""
        model = self.model
        if not model._engram_context_overlap:
            return
        max_tok = getattr(self.model_config, "max_num_tokens", None)
        if isinstance(max_tok, int) and max_tok > 0:
            clamped = min(max_tok, 32768)
            if clamped <= _ENGRAM_CONTEXT_MIN_TOKENS:
                model._engram_ep2_p2p_ready = False
                return
            model._engram_ep2_p2p_max_tokens = clamped
        if model._ep2_p2p_channels is None:
            model._ep2_p2p_channels = {}
        from ..distributed.ep2_ctx_p2p import probe_ep2_p2p_capability

        model._engram_ep2_p2p_ready = probe_ep2_p2p_capability(self.model_config.mapping)

    def _prepare_engram_ll_allgather(self) -> None:
        """Gather the Engram head shards of tensor-parallel attention with one peer-memory launch
        (``distributed.ll_allgather``) instead of NCCL where the group has peer memory. Collective
        over the TP group; one gather serves every Engram layer."""
        engrams = [
            engram
            for layer in self._post_load_decoder_layers()
            if isinstance(engram := getattr(layer, "engram", None), DeepseekV41Engram)
            and engram.multi_head_embedding.shard_heads
            and not engram.enable_attention_dp
        ]
        if not engrams:
            return
        if getattr(self.model_config.mapping, "moe_replica_size", 1) == 3:
            # The optional gather would allocate another peer window after the
            # mandatory workspaces. Use NCCL and replicated WKV on every group.
            return
        if engrams[0]._ll_allgather is None:
            from ..distributed.ll_allgather import LowLatencyAllGather

            gather = LowLatencyAllGather.create(self.model_config.mapping)
            if gather is None:
                logger.info(
                    "DeepSeek-V4.1 Engram: peer-memory all-gather unsupported here; keeping NCCL"
                )
                return
            for engram in engrams:
                engram.set_ll_allgather(gather)
            logger.info(
                f"DeepSeek-V4.1 Engram: low-latency all-gather for {len(engrams)} layers "
                f"({gather.transport} peer memory)"
            )
        # WKV shards serve only projections launched ahead of their layer; they copy the loaded
        # scales, so every load refreshes them.
        scheduled = {
            target
            for targets in self.model._engram_projection_schedule.values()
            for target in targets
        }
        sharded = [
            engram.layer_id
            for engram in engrams
            if engram.layer_id in scheduled and engram.set_wkv_shard()
        ]
        if sharded:
            logger.info(
                f"DeepSeek-V4.1 Engram: WKV column shards (1/{self.model_config.mapping.tp_size}) "
                f"for the precomputed projections of layers {sharded}"
            )

    def _prepare_engram_adp_exchange(self) -> None:
        """Under attention DP, exchange the Engram hash rows and push the looked-up rows to their
        requesters through peer memory instead of the NCCL hash all-gather and row all-to-all
        (``modules.engram.adp_exchange``) on engines whose forwards are all decode-sized. Collective
        over the tensor-parallel group; built once (``post_load_weights`` may run again)."""
        model = self.model
        if model._engram_adp_exchange is not None:
            return
        mapping = self.model_config.mapping
        engrams = [
            engram
            for layer in self._post_load_decoder_layers()
            if isinstance(engram := getattr(layer, "engram", None), DeepseekV41Engram)
        ]
        if not (mapping.enable_attention_dp and mapping.tp_size > 1) or not engrams:
            return
        reason = None
        if mapping.has_pp() or mapping.cp_size > 1:
            reason = "pipeline or context parallelism is enabled"
        elif len(engrams) > 2:
            reason = f"{len(engrams)} Engram layers (supported: 1 or 2)"
        elif [e.layer_id for e in engrams] != list(model.engram_layer_ids):
            reason = "the Engram layers on this rank differ from the model's Engram layer ids"
        elif not all(e.exchanges_token_rows for e in engrams):
            reason = "the Engram tables are not head shards exchanged by token rows"
        else:
            tables = [e.multi_head_embedding for e in engrams]
            geometry = {
                (t.num_heads, t.embedding_dim, t.block_size, t.dtype, e.exchange_start)
                for e, t in zip(engrams, tables)
            }
            if len(geometry) != 1 or tables[0].dtype != torch.bfloat16:
                reason = "the Engram tables are not equally shaped BF16-output head shards"
        if reason is not None:
            logger.info(f"DeepSeek-V4.1 Engram ADP exchange off: {reason}")
            return
        engram = engrams[0]
        table = engram.multi_head_embedding
        from ..distributed.communicator import Distributed

        local_native = adp_exchange._supports_sm103_fast_exchange(
            engram.exchange_size, table.embedding_dim, table.block_size
        )
        dist = Distributed.get(mapping)
        native_flags = dist.tp_allgather(bool(local_native))
        if any(native_flags) and not all(native_flags):
            logger.warning(
                "DeepSeek-V4.1 Engram ADP exchange off: inconsistent SM103 native eligibility "
                f"across TP ranks ({native_flags}); keeping NCCL on all ranks."
            )
            return
        all_native = all(native_flags)
        capacity = adp_exchange.engine_capacity(
            self.model_config.max_num_tokens, use_sm103=all_native
        )
        if capacity is None:
            logger.info(
                f"DeepSeek-V4.1 Engram ADP exchange off: max_num_tokens "
                f"{self.model_config.max_num_tokens} exceeds the exchange's rows per rank"
            )
            return
        model._engram_adp_exchange = adp_exchange.EngramAdpExchange.create(
            mapping,
            engram.exchange_start,
            engram.exchange_size,
            capacity,
            table.num_heads,
            table.embedding_dim,
            len(engrams),
            block_size=table.block_size,
            use_sm103=all_native,
        )
        if model._engram_adp_exchange is None:
            logger.info("DeepSeek-V4.1 Engram ADP exchange off: no peer memory (IPC or MNNVL)")
            return
        model._engram_exchange_layers = tuple(e.layer_id for e in engrams)

    def __init__(self, model_config: ModelConfig[PretrainedConfig]):
        # Both of these are refusals rather than silent degradations: each one
        # would otherwise produce numerically wrong output that looks like a
        # model bug.
        #
        # Pipeline parallelism: the lagged `pre` is a second piece of
        # cross-layer state, carried on `HCState.pre_mix` alongside the residual.
        # `DeepseekV4Model.forward`'s PP branch passes hidden states between
        # ranks and has no channel for it, so a PP split would restart every
        # rank's stream from the identity seed. The release target is TP8/EP8 on
        # one node, so nothing needs it yet.
        if model_config.mapping is not None and model_config.mapping.has_pp():
            raise ValueError(
                "DeepSeek-V4.1 does not support pipeline parallelism: its mHC "
                "stream carries a lagged `pre` across layer boundaries "
                "(HCState.pre_mix) that the PP hidden-state exchange does not "
                "transport. Use tensor/expert parallelism instead "
                f"(got pp_size={model_config.mapping.pp_size})."
            )
        # V4.1's heterogeneous MTP stages are built by modeling_dspark_v41.
        # Other draft builders do not implement its lagged mHC semantics.
        if (
            model_config.spec_config is not None
            and not model_config.spec_config.spec_dec_mode.is_dspark()
        ):
            raise ValueError(
                "DeepSeek-V4.1 supports its embedded DSpark draft stages; "
                "ordinary MTP and other speculative draft modes are not supported "
                f"(got spec_config={type(model_config.spec_config).__name__})."
            )
        if (
            disagg_context_decoder_skipping_enabled(
                getattr(model_config, "extra_attrs", {}).get("bounded_replay_on_generation", False)
            )
            and model_config.spec_config is not None
        ):
            raise ValueError(
                "Context decoder skipping requires speculative decoding to be disabled"
            )
        _validate_candidate_prefilter(model_config)
        super().__init__(model_config)

    def prepare_adp_inputs(
        self, attn_metadata, *, all_token_states_required: bool, requests=None
    ) -> None:
        self.model.prepare_adp_inputs(
            attn_metadata,
            all_token_states_required=all_token_states_required,
            requests=requests,
        )

    def prepare_breakable_cuda_graph_replay(self, inputs: dict[str, Any]) -> None:
        """Refresh mutable model state before replay skips the Python model body."""
        if inputs.get("multimodal_params") or inputs.get("image_mask") is not None:
            raise ValueError(
                "DeepSeek-V4.1 breakable CUDA graph replay does not support multimodal inputs: "
                "Engram image masks are not refreshed during replay"
            )
        attn_metadata = inputs["attn_metadata"]
        attn_metadata.begin_model_forward()
        if self.model.use_engram and self.model.engram_hash_provider is not None:
            input_ids = inputs["input_ids"]
            self.model._compute_engram_hashes(
                input_ids,
                inputs.get("position_ids"),
                attn_metadata,
                padded_num_tokens=input_ids.numel(),
                refresh=True,
            )

    def prepare_request_inputs(
        self, scheduled_requests, attn_metadata, promoted_context_request_ids=frozenset()
    ) -> None:
        """Restore Engram's raw n-gram lookback without widening model inputs."""
        provider = getattr(self.model, "engram_hash_provider", None)
        if provider is None or not getattr(self.model, "use_engram", False):
            return
        contexts = [
            request for request in scheduled_requests.context_requests if not request.is_dummy
        ]
        if promoted_context_request_ids:
            contexts.extend(
                request
                for request in scheduled_requests.generation_requests
                if not request.is_dummy and request.py_request_id in promoted_context_request_ids
            )
        if not contexts:
            return
        lookback = provider.config.max_ngram_size - 1
        prefixes = {}
        from ..pyexecutor.ced_replay import encoder_replay_tokens

        token_masks = {}
        for request in contexts:
            disagg_params = getattr(request, "py_disaggregated_params", None)
            if (
                disagg_params is not None
                and disagg_params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST
            ):
                end = request.prompt_len
                tail_mask = _engram_history_text_mask(request, max(0, end - lookback), end)
                if tail_mask is not None and not all(tail_mask):
                    raise ValueError(
                        "DeepSeek-V4.1 image spans in the Engram prompt lookback require "
                        "context-first disaggregation"
                    )
            start = request.context_current_position - encoder_replay_tokens(request)
            prefix_start = max(0, start - lookback)
            prefixes[request.py_request_id] = (
                start,
                list(request.get_tokens_range(0, prefix_start, start)),
            )
            mask = _engram_history_text_mask(request, prefix_start, start)
            if mask is not None:
                token_masks[request.py_request_id] = mask
        provider.seed_context_history(
            [
                request.py_request_id
                for request in scheduled_requests.all_requests()
                if not request.is_dummy
            ],
            prefixes,
            max_seq_len=attn_metadata.kv_cache_manager.max_seq_len,
            device=self.model.embed_tokens.weight.device,
            token_masks=token_masks or None,
        )

    def prepare_disagg_generation_request(self, request: "LlmRequest") -> None:
        """Restore prompt lookback, retaining image boundaries after KV transfer."""
        provider = self.model.engram_hash_provider
        if provider is None or not self.model.use_engram:
            return
        end = request.prompt_len
        start = max(0, end - provider.config.max_ngram_size + 1)
        mask = _engram_history_text_mask(request, start, end)
        provider.queue_history_seed(
            request.py_request_id,
            start,
            request.get_tokens_range(0, start, end),
            token_mask=mask,
        )

    @classmethod
    def get_model_defaults(cls, llm_args: "TorchLlmArgs") -> dict:
        """Default to cached-context MLA and SWA scratch reuse for replay.

        Scratch covers temporary chunk KV; retained replay-window pages stay
        addressable when Decoder metadata is rebuilt. Cross-request prefix reuse
        retains required Encoder checkpoints unless Encoder replay permits
        independent eviction and recomputation.
        Deferred execution keeps prefix reuse disabled by default.

        A replay deployment also needs ``enable_chunked_prefill=True`` to enable
        cached-context MLA while ``kv_cache_config.enable_block_reuse=False``.
        The chunked-prefill capability is needed even when a prompt fits within
        one scheduler chunk: decoder query rows attend to the full cache that
        the encoder pass has already written.
        """
        defaults = super().get_model_defaults(llm_args)
        # CSA2 does not use V4's SM90 packed-cache dtype default.
        defaults["kv_cache_config"].pop("dtype", None)
        if decoder_bounded_replay_enabled():
            defaults["enable_chunked_prefill"] = True
            defaults.setdefault("kv_cache_config", {})["enable_block_reuse"] = False
        return defaults

    def forward(
        self,
        *args,
        return_context_logits: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """Tell the model body whether anything downstream reads non-final rows.

        ``return_context_logits`` cannot simply be inspected inside the body:
        ``SpecDecOneEngineForCausalLM.forward`` takes it as a named parameter and
        consumes it itself, so it never appears in the ``**kwargs`` forwarded to
        ``self.model``. Hence a separate key, and hence it is *derived* here rather
        than read from the metadata -- the body must not have to guess.
        """
        all_token_states_required = bool(return_context_logits)
        spec_metadata = kwargs.get("spec_metadata")
        if (
            isinstance(spec_metadata, DSparkSpecMetadata)
            and spec_metadata.gather_ids is not None
            and spec_metadata._requires_all_context_logits is not None
        ):
            # The engine uses return_context_logits for both full context
            # logits and sparse speculative gather. Only its explicit demand
            # can disambiguate them; unknown/direct callers remain conservative.
            all_token_states_required = spec_metadata._requires_all_context_logits
        kwargs["all_token_states_required"] = all_token_states_required
        return super().forward(*args, return_context_logits=return_context_logits, **kwargs)

    def register_cuda_graph_pre_replay_hooks(self, runner) -> None:
        """Refresh local hash rows before the captured DP gather and lookup."""
        if not self.model.use_engram:
            return
        provider = self.model.engram_hash_provider
        if provider is None:
            return

        def _refresh(
            key, num_tokens: int, static_tensors: dict[str, Any], current_inputs: dict[str, Any]
        ) -> None:
            if current_inputs.get("input_ids") is None:
                return
            attn_metadata = current_inputs.get("attn_metadata")
            if attn_metadata is None:
                raise ValueError("Engram CUDA graph replay requires attention metadata.")
            position_ids = static_tensors.get("position_ids")
            self.model._compute_engram_hashes(
                static_tensors["input_ids"][:num_tokens],
                None if position_ids is None else position_ids[..., :num_tokens],
                attn_metadata,
                padded_num_tokens=num_tokens,
                refresh=True,
            )

        runner.register_pre_replay_hook(EngramPreReplayHook(provider, _refresh))
