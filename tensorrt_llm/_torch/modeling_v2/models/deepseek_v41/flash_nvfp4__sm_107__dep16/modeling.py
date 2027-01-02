# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: deepseek-v4.1-flash-nvfp4 / sm_107 / dep16, the MID and HI generation servers: attention DP
over 16 ranks, the routed experts on MegaMoE (EP16), embedded DSpark, text only."""

import collections
import contextlib
import dataclasses
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.host_staging import copy_host_to_device
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import MoeLoadBalancer, PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_decoder_replay import (
    csa2_complete_encoder_replay,
    csa2_encoder_recovery,
    csa2_encoder_replay_tokens,
    csa2_replay_plan,
    csa2_replay_policy,
    csa2_step_replay_plan,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (
    SMALL_M_ROWS,
    csa2_mxfp8_agree_tactics,
    csa2_mxfp8_gemm_prewarm,
    csa2_mxfp8_gemm_tune_rows,
    csa2_mxfp8_graph_rows,
    csa2_mxfp8_linear,
    csa2_mxfp8_tune_engine_gemm,
    mxfp8_row_scales,
    mxfp8_swizzled_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope import (
    csa2_rope_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
    csa2_stock_rope_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.comm.engine_comm import (
    engine_allgather,
    engine_allreduce,
    engine_allreduce_create,
    engine_alltoallv_tokens,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.embedding.token_embedding import (
    token_embedding,
    token_embedding_create,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_adp_exchange import (  # noqa: E501
    engram_adp_exchange_create,
    engram_adp_exchange_hashes,
    engram_adp_push,
    engram_adp_receive,
    engram_adp_takes,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_gate_fused import (
    engram_gate_fused,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_history_slots import (
    EngramHistorySlots,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_lookback_hash import (
    MAX_ROWS as ENGRAM_HASH_MAX_ROWS,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_lookback_hash import (
    engram_lookback_hash,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_table.table import (
    ShardedFp8MultiHeadEmbedding,
    engram_table_mxfp4,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_polled_reduce import (
    MegaMoePolledRows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.engram_gate import engram_gate
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_boundary import (
    hc_boundary,
    hc_boundary_prewarm,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_collapse import hc_collapse
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_entry import hc_entry
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_lagged_coefficients import (  # noqa: E501
    MMA_MAX_ROWS as _COEFF_MMA_MAX_ROWS,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_lagged_coefficients import (  # noqa: E501
    SMALL_MAX_ROWS as _ANY_COEFF_MAX_ROWS,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_lagged_coefficients import (  # noqa: E501
    hc_lagged_coefficients,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_lowm import (
    hc_split_enabled,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_mega_boundary import (
    hc_mega_boundary,
    hc_mega_boundary_prewarm,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_polled_fold import (
    hc_polled_close,
    hc_polled_fold,
    hc_polled_fold_relay,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (
    hc_post_collapse_norm,
    shared_add_pair,
    shared_add_sum,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_mapping import (
    hc_post_mapping,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pre import hc_pre
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pre_mapping import (
    hc_pre_mapping,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.step_hooks import (
    steady_decode_hooks,
    step_hooks,
)
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.models.modeling_utils import DecoderModel
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.speculative.dspark import DSparkSpecMetadata
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm._utils import maybe_pin_memory
from tensorrt_llm.logger import logger

from ..common import Fp8Rows, KvPools, arm_dspark_draft, opt_into_small_m_gemm, text_model_config
from ..engram_hash import ENGRAM_RING, EngramHash, engram_buckets
from ..image_input import refuse_image_request, refuse_image_step
from ..limits import bounded_replay_on_generation, checkpoint_dir, dep_refused, require_peer_memory
from ..loaders import load_head
from ..shared_expert import SHARED_EXPERT_SM107_MEGAMOE_SMS, K32SharedExpert
from ..swa_tables import engine_swa_tables
from . import weights as _weights
from .attention import StepCtx, _Attention
from .megamoe import _MegaMoe, attach_build, prime, resolve_megamoe_config
from .ops.residual.ob_mhc_kplane import (
    OB_MHC_KPLANE_MAX_ROWS,
    OB_MHC_KPLANE_MIN_ROWS,
    ob_mhc_kplane,
)

_BLOCK = 32  # FP8 block edge of the checkpoint's dense weights
_HC_POST_MULT = 2.0  # post-mix scale of the Hyper-Connections (`post = 2 * sigmoid(.)`)
_RING = ENGRAM_RING  # positions of history per slot
_MAX_REQS = 4096
# The most rows per rank the Engram exchange's peer buffers hold; a larger `max_num_tokens` keeps the all-gather.
_ENGRAM_EXCHANGE_MAX_ROWS = 2048
# rows of an eager generation step on the paged path (a CUDA-graph step takes any width)
_PAGED_MAX_ROWS = 4096
_EAGER_ROWS_CACHED = 8  # eager step shapes whose `_uniform_rows` constants are kept
# decode boundaries of up to these rows split (coefficients beside the sub-layer)
_SM107_SPLIT_MAX_ROWS = 1024
# steps of up to these rows leave the polled top-k reduce to the next attention entry
_POLLED_FOLD_MAX_ROWS = 384
# FFN entries take the few-CTA coefficient kernel from 960 rows (beside MegaMoE)
_SM107_FFN_COEF_MMA_MAX_ROWS = 959
# graph steps of up to these rows project the Engram rows beside the stream
_ENGRAM_BESIDE_MAX_ROWS = 384


class _Engram(nn.Module):
    """Adds a gated n-gram lookup into the residual stream (layers 1 and 14)."""

    # the pinned host table is filled in place, which only the regular checkpoint load does
    _requires_regular_checkpoint_loading = True
    # engine hook: the DSpark drafter's MXFP8 projections run their tuned FlashInfer tactics in decode graphs
    _use_flashinfer_mxfp8_decode_graph_default = True

    def __init__(self, cfg, mapping, hash_index: int):
        super().__init__()
        self.mapping = mapping
        self.hash_index = hash_index
        self.hc = cfg.hc_mult
        self.dim = cfg.hidden_size
        self.head_dim = cfg.engram_head_dim
        self.cfg = cfg  # its quantization config picks the table format at load
        self.eps = cfg.rms_norm_eps
        self.cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads
        self.bucket_sizes = engram_buckets(cfg)[1][hash_index]
        # heads sharded over the exchange group: the TP group, or the largest rank group whose size divides them
        tp = mapping.tp_size
        self.group_start, self.group_size = 0, tp
        if self.cols % tp:
            divisors = [d for d in range(2, tp) if tp % d == 0 and self.cols % d == 0]
            self.group_size = max(divisors, default=tp)
            self.group_start = mapping.tp_rank - mapping.tp_rank % self.group_size
        # global ranks of the exchange group (the members of the attention-DP all-to-all)
        self.group_ranks = list(
            mapping.tp_group[self.group_start : self.group_start + self.group_size]
        )
        # attention-DP peer-memory exchange (`ModelingV2Core._engram_exchange_setup`), this layer's push event, stream
        self.exchange = None
        self.push_event = None
        self.stream = None
        self._beside_events = (torch.cuda.Event(), torch.cuda.Event())  # (fork, projection done)
        # The table stays FP8 as stored, in pinned host memory (see `load`).
        self.table = None
        self.wkv = None
        self.q_weight = nn.Parameter(torch.ones(self.hc, self.dim), requires_grad=False)
        self.k_weight = nn.Parameter(torch.ones(self.hc, self.dim), requires_grad=False)
        self.gate_w = None  # q_weight * k_weight in fp32 (see `load`)
        self.allreduce = engine_allreduce_create(mapping)

    def load(self, weights, prefix: str, device, share_key: Optional[str]) -> None:
        emb = weights[prefix + "embed.weight"]
        sc = weights[prefix + "embed.scale"]
        # stock's MXFP4 Engram tables: E2M1 pairs, D / 2 bytes a row
        mxfp4 = engram_table_mxfp4(self.cfg, prefix)
        self.table = ShardedFp8MultiHeadEmbedding(
            list_of_N=list(self.bucket_sizes),
            D=self.head_dim,
            block_size=_BLOCK,
            dtype=torch.bfloat16,
            tp_size=self.group_size,
            tp_rank=self.mapping.tp_rank - self.group_start,
            share_key=share_key,
            mxfp4=mxfp4,
        )
        self.table.to(
            device
        )  # the offsets buffer follows the model to the GPU; the host tables stay put
        self.table.load_weights(
            {
                "weight": Fp8Rows(emb, torch.uint8 if mxfp4 else torch.float8_e4m3fn),
                "scale": Fp8Rows(sc, torch.float8_e8m0fnu),
            }
        )
        # the k | v projection on the checkpoint's E4M3 bytes (an MXFP8 GEMM, as the engine's engram projection runs)
        w = weights[prefix + "wkv.weight"].to(device)
        if w.dtype != torch.float8_e4m3fn:
            # MV2-EXCEPTION(routing): the engram wkv's storage dtype is known only after the weights are read, so it is
            # declined at load; auto still falls back to V1
            raise NoTarget(
                f"the deepseek_v41 dep16 target does not implement: {prefix}wkv.weight in {w.dtype} (the engram wkv "
                "is E4M3 in the checkpoint)"
            )
        self.wkv = w.contiguous()
        self.wkv_s = mxfp8_row_scales(weights[prefix + "wkv.scale"].to(device), tuple(w.shape))
        self.wkv_sw = mxfp8_swizzled_scales(self.wkv_s)
        self.wkv_alpha = torch.ones(1, dtype=torch.float32, device=device)
        self.q_weight.data.copy_(weights[prefix + "q_weight"])
        self.k_weight.data.copy_(weights[prefix + "k_weight"])
        # the fp32 product of the two gate norms the fused gate reads (the kernel's precomputed-product form)
        self.gate_w = (self.q_weight.float() * self.k_weight.float()).contiguous()

    def _lookup(self, ids: torch.Tensor, rows: Optional[slice] = None) -> torch.Tensor:
        """ids [m, cols] -> [m, cols, head_dim] bf16: this rank's table shard at its columns (only in `rows` when
        given), 0 elsewhere."""
        out = self.table(ids)
        if out.shape[1] == self.cols:
            return out
        full = out.new_zeros(ids.shape[0], self.cols, self.head_dim)
        rows = slice(None) if rows is None else rows
        full[rows, self.table.head_start : self.table.head_start + out.shape[1]] = out[rows]
        return full

    def precompute(self, ids: torch.Tensor, all_rank_num_tokens, stream: torch.cuda.Stream):
        """The engine's `DeepseekV41Engram.precompute`: this rank's heads of the group's hash rows, looked up on
        `stream` beside the first layers -> `(rows, counts, event)`, or None when the group has no tokens."""
        sizes = all_rank_num_tokens
        g0 = self.group_start
        counts = [int(c) for c in sizes[g0 : g0 + self.group_size]]
        if not sum(counts):
            return None
        gathered = engine_allgather(ids, self.mapping, 0, sizes)
        group_ids = gathered.narrow(0, sum(sizes[:g0]), sum(counts))
        caller = torch.cuda.current_stream()
        stream.wait_stream(caller)
        group_ids.record_stream(stream)
        event = torch.cuda.Event()
        with torch.cuda.stream(stream):
            local = self.table(
                group_ids, background=True
            )  # [group tokens, this rank's heads, head_dim]
            event.record()
        local.record_stream(caller)
        return local, counts, event

    def project_beside(self, all_rank_num_tokens, exchanged) -> tuple:
        """`project` of an exchange round on the stream that pushed it, forked from the current stream here ->
        `(rows, event)` for `forward(projected=...)`."""
        fork, done = self._beside_events
        fork.record()
        with torch.cuda.stream(self.stream):
            fork.wait()
            kv = self.project(None, all_rank_num_tokens, exchanged)
            done.record()
        return kv, done

    def forward(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        all_rank_num_tokens,
        exchanged=None,
        pre=None,
        projected=None,
    ) -> torch.Tensor:
        """x [n, hc, d]; ids [n, cols] -> x + gate * value; `exchanged` / `pre` / `projected`: this forward's exchange
        round, precompute, `project_beside` rows, or None."""
        if projected is None:
            kv = self.project(ids, all_rank_num_tokens, exchanged, pre)
        else:
            kv, done = projected
            torch.cuda.current_stream().wait_event(done)
            kv.record_stream(torch.cuda.current_stream())
        if x.shape[0]:  # one launch over the WKV output, as stock
            return engram_gate_fused(
                x.contiguous(), kv, self.q_weight, self.k_weight, self.gate_w, self.eps
            )
        key, value = torch.split(kv, [self.hc * self.dim, self.dim], dim=-1)
        key = key.unflatten(-1, (self.hc, self.dim))
        return engram_gate(x, key, value, self.q_weight, self.k_weight, self.eps, None)

    def project(
        self, ids: Optional[torch.Tensor], all_rank_num_tokens, exchanged=None, pre=None
    ) -> torch.Tensor:
        """The gate's key | value rows `[n, (hc + 1) * d]` of this step's n-grams: the looked-up rows through `wkv`
        (the residual stream is not read)."""
        sizes = all_rank_num_tokens
        if pre is not None:
            # looked up beside the first layers (`precompute`): each member gets its tokens' rows of every shard
            local, counts, event = pre
            torch.cuda.current_stream().wait_event(event)
            shards = engine_alltoallv_tokens(
                local.reshape(local.shape[0], -1).contiguous(),
                counts,
                self.group_ranks,
                self.mapping.tp_rank - self.group_start,
            )
            emb = torch.cat(shards.unbind(), dim=-1)  # [n, cols * head_dim]
        elif exchanged is not None:
            # This rank's push of the layer (side stream) before its receive, as the exchange protocol requires.
            torch.cuda.current_stream().wait_event(self.push_event)
            emb = engram_adp_receive(
                self.exchange, exchanged, self.hash_index
            )  # [n, cols * head_dim]
        elif self.table.shard_heads:
            # gather the group's hash rows, look up this rank's heads, send every member its tokens' rows
            g0, g1 = self.group_start, self.group_start + self.group_size
            counts = [int(c) for c in sizes[g0:g1]]
            if not sum(counts):
                emb = ids.new_empty((0, self.cols * self.head_dim), dtype=torch.bfloat16)
            else:
                gathered = engine_allgather(ids, self.mapping, 0, sizes)
                group_ids = gathered.narrow(0, sum(sizes[:g0]), sum(counts))
                local = self.table(group_ids)  # [group tokens, this rank's heads, head_dim]
                shards = engine_alltoallv_tokens(
                    local.reshape(local.shape[0], -1).contiguous(),
                    counts,
                    self.group_ranks,
                    self.mapping.tp_rank - g0,
                )
                emb = torch.cat(shards.unbind(), dim=-1)  # [n, cols * head_dim]
        else:
            # row-sharded tables: look up this rank's rows of the group's tokens, sum the shards, keep own rows
            gathered = engine_allgather(ids, self.mapping, 0, sizes)
            g0, g1 = self.group_start, self.group_start + self.group_size
            group_rows = (
                slice(sum(sizes[:g0]), sum(sizes[:g1]))
                if self.group_size < self.mapping.tp_size
                else None
            )
            emb = engine_allreduce(self.allreduce, self._lookup(gathered, group_rows))
            first = sum(sizes[: self.mapping.tp_rank])
            emb = emb[first : first + ids.shape[0]]
        return csa2_mxfp8_linear(emb.flatten(1), self.wkv, self.wkv_s, self.wkv_sw, self.wkv_alpha)


@dataclass
class _HcState:
    """The residual stream between layers. A *deferred* state (`post` set) leaves the last FFN's output `x_prev` and
    its post update to the next boundary; `coeff_event` marks coefficients still computed on the side stream."""

    residual: torch.Tensor  # [n, hc, d] bf16
    pre_mix: torch.Tensor  # [n, hc] fp32
    post: Optional[torch.Tensor] = None  # [n, hc] fp32
    comb: Optional[torch.Tensor] = None  # [n, hc, hc] fp32
    x_prev: Optional[torch.Tensor] = None  # [n, d] bf16, `MegaMoePolledRows` or a `shared_add_pair`
    coeff_event: Optional[torch.cuda.Event] = None

    @property
    def deferred(self) -> bool:
        return self.post is not None

    def wait_coefficients(self) -> None:
        if self.coeff_event is not None:
            torch.cuda.current_stream().wait_event(self.coeff_event)
            self.coeff_event = None

    def reduced_x_prev(self, keep_pair: bool = False) -> torch.Tensor:
        """`x_prev` as one tensor; with `keep_pair` a (routed, shared) pair stays a pair (its consumer adds it)."""
        if not keep_pair:
            self.x_prev = _ffn_sum(self.x_prev)
        return self.x_prev


def _ffn_sum(x):
    """An FFN output left for its consumer, as a tensor: a MegaMoE launch's polled rows reduced by the launch's own
    reduce plus the shared output (`MegaMoePolledRows.finalize`), a (routed, shared) pair added, a tensor as is."""
    if isinstance(x, MegaMoePolledRows):
        return x.finalize()
    return shared_add_sum(x)


def _post_mapping_input(st: "_HcState"):
    """The deferred FFN output for `hc_post_mapping`: a (routed, shared) pair as is (added in the mapping's launch);
    polled rows summed first, as their reduce does not wait for the shared output and coefficients the mapping reads."""
    x = st.reduced_x_prev(keep_pair=True)
    return x.finalize() if isinstance(x, MegaMoePolledRows) else x


class _Layer(nn.Module):
    def __init__(
        self, model_config: ModelConfig, layer_idx: int, aux_stream_dict, engram_slot, mega_cfg
    ):
        super().__init__()
        cfg = model_config.pretrained_config
        self.layer_idx = layer_idx
        self.mapping = model_config.mapping
        self.dim = cfg.hidden_size
        self.hc = cfg.hc_mult
        self.sinkhorn = cfg.hc_sinkhorn_iters
        self.hc_eps = cfg.hc_eps
        self.norm_eps = cfg.rms_norm_eps

        self.attn = _Attention(cfg, layer_idx)
        sparse = getattr(model_config, "sparse_attention_config", None)
        self.attn.heuristic_topk = bool(getattr(sparse, "enable_heuristic_topk", False))
        self.attn.prefill_self_sampling = bool(getattr(sparse, "use_self_sampling_topk", True))
        self.attn_norm = nn.Parameter(
            torch.ones(self.dim, dtype=torch.bfloat16), requires_grad=False
        )
        self.ffn_norm = nn.Parameter(
            torch.ones(self.dim, dtype=torch.bfloat16), requires_grad=False
        )
        mix = (2 + self.hc) * self.hc
        for n in ("attn", "ffn"):
            setattr(
                self,
                f"hc_{n}_fn",
                nn.Parameter(torch.empty(mix, self.hc * self.dim), requires_grad=False),
            )
            setattr(self, f"hc_{n}_base", nn.Parameter(torch.empty(mix), requires_grad=False))
            setattr(self, f"hc_{n}_scale", nn.Parameter(torch.empty(3), requires_grad=False))
            setattr(
                self, f"hc_{n}_bw", None
            )  # `hc_boundary.prepare_weight(fn)`, built after the weights are loaded
        self.moe = _MegaMoe(cfg, mega_cfg, layer_idx)
        self.shared = K32SharedExpert(self.dim, cfg.moe_intermediate_size, cfg.swiglu_limit)
        self.engram = _Engram(cfg, self.mapping, engram_slot) if engram_slot is not None else None
        self._coeff_stream = (aux_stream_dict or {}).get(AuxStreamType.MhcCoefficients)
        # the attention's generation-step side work (index weights, compressed rows or the query projection)
        self.attn.side_stream = (aux_stream_dict or {}).get(AuxStreamType.Attention)
        self.attn.query_stream = (aux_stream_dict or {}).get(
            AuxStreamType.MlaIndexer
        )  # index-source q_b, next to the index q_b
        self.attn.weights_stream = (aux_stream_dict or {}).get(
            AuxStreamType.MlaIndexerAux
        )  # index weights, next to the compressor
        self._events = {
            k: (torch.cuda.Event(), torch.cuda.Event()) for k in ("attn", "ffn", "shared")
        }
        # the shared expert beside the routed experts (the built-in MoE's shared-expert overlap): its own stream
        self._shared_stream = (aux_stream_dict or {}).get(AuxStreamType.MoeShared)
        self._coeff_state = {}  # per boundary: the one-launch coefficient kernels' counters (`post_load`)

    def post_load(self) -> None:
        for n in ("attn", "ffn"):
            setattr(self, f"hc_{n}_bw", hc_boundary.prepare_weight(getattr(self, f"hc_{n}_fn")))
            # the FFN entry's coefficients run beside the MegaMoE launch
            mma_max_rows = _SM107_FFN_COEF_MMA_MAX_ROWS if n == "ffn" else _COEFF_MMA_MAX_ROWS
            self._coeff_state[n] = hc_lagged_coefficients.prepare_state(
                self.hc_attn_fn.device, mma_max_rows
            )
        torch.cuda.current_stream().synchronize()

    def _ffn(self, x: torch.Tensor, all_rank_num_tokens):
        # MV2-EXCEPTION(target): graph-captured vs eager is this step's input (`do_multi_stream()`): only a graph step
        # runs the shared expert on its side stream, beside the routed experts.
        if self._shared_stream is None or not do_multi_stream() or x.shape[0] == 0:
            routed = self.moe(x, all_rank_num_tokens)
            return torch.add(routed, self.shared(x)).to(x.dtype)  # bf16: fp32 sum, one rounding
        # `x` stays referenced until the join below: the side stream's reads of it need no `record_stream`
        fork, done = self._events["shared"]
        fork.record()
        with torch.cuda.stream(self._shared_stream):
            fork.wait()
            # beside the MegaMoE launch its DeepGEMM grid is capped (the same bits)
            shared = self.shared(x, max_sms=SHARED_EXPERT_SM107_MEGAMOE_SMS)
            done.record()
        if x.shape[0] <= _POLLED_FOLD_MAX_ROWS:
            # a generation-phase bucket leaves its top-k reduce to the next attention entry, which waits on the relay
            routed = self.moe(x, all_rank_num_tokens, polled=True)
            if isinstance(routed, MegaMoePolledRows):
                hc_polled_fold_relay()
                torch.cuda.current_stream().wait_event(done)
                routed.shared = shared
                return routed
        else:
            routed = self.moe(x, all_rank_num_tokens)
        torch.cuda.current_stream().wait_event(done)
        if routed.dtype == shared.dtype == torch.bfloat16:
            # the next boundary adds the pair (a split attention entry as it loads it, with the add's bits)
            return shared_add_pair(routed, shared)
        # one launch: torch's bf16 add sums in fp32 and rounds once, the bits of the fp32 add cast back
        return torch.add(routed, shared).to(x.dtype)

    def _split(self, n: int, ffn: bool = False, post_update: bool = True) -> bool:
        """Whether a boundary of `n` rows splits (critical half inline, coefficients beside the sub-layer): under a
        multi-stream forward, up to `_SM107_SPLIT_MAX_ROWS` rows, past 64 only where the coefficient kernel is ready."""
        # MV2-EXCEPTION(target): graph-captured vs eager is this step's input; inside a capture
        # `hc_lagged_coefficients.ready` answers whether that row count's kernel was compiled at warm-up.
        if not (self._coeff_stream is not None and do_multi_stream()):
            return False
        if not hc_split_enabled(
            n,
            self.dim,
            self.hc,
            mega_mhc=post_update and not ffn,
            sm107_max_rows=_SM107_SPLIT_MAX_ROWS,
        ):
            return False
        which = "ffn" if ffn else "attn"
        if n <= _ANY_COEFF_MAX_ROWS:
            return True  # an uncompiled small-batch kernel leaves these rows to the two-launch coefficients
        fn, state = getattr(self, f"hc_{which}_fn"), self._coeff_state[which]
        return hc_lagged_coefficients.ready(n, self.dim, self.sinkhorn, state, fn)

    def _coefficients(self, which: str, residual: torch.Tensor):
        """The boundary's own (pre, post, comb) on the side stream -> (pre, post, comb, event to wait on): the
        built-in model's one-launch coefficient kernels by row count (`hc_lagged_coefficients`)."""
        args = (getattr(self, f"hc_{which}_fn"), getattr(self, f"hc_{which}_bw"), getattr(self, f"hc_{which}_scale"),
                getattr(self, f"hc_{which}_base"), self.hc, self.sinkhorn, self.norm_eps, self.hc_eps,
                _HC_POST_MULT)  # fmt: skip
        fork, done = self._events[which]
        fork.record()
        with torch.cuda.stream(self._coeff_stream):
            fork.wait()
            pre, post, comb = hc_lagged_coefficients(residual, self._coeff_state[which], *args)
            done.record()
        return pre, post, comb, done

    def _boundary(self, which, x_prev, residual, post_prev, comb_prev, pre_mix, mxfp8=None):
        """One lagged boundary -> (residual, pre, post, comb, normalized input, [its MXFP8 copy or None, with
        `mxfp8` given,] the event `comb` is pending on or None)."""
        norm = self.attn_norm if which == "attn" else self.ffn_norm
        fn, bw = getattr(self, f"hc_{which}_fn"), getattr(self, f"hc_{which}_bw")
        scale, base = getattr(self, f"hc_{which}_scale"), getattr(self, f"hc_{which}_base")
        n = residual.shape[0]
        args = (self.hc, self.sinkhorn, self.norm_eps, self.norm_eps, self.hc_eps, _HC_POST_MULT)
        with_post, mx = x_prev is not None, bool(mxfp8)
        # A multi-stream forward compiles only the deferred-Sinkhorn variant, so it is checked first.
        # MV2-EXCEPTION(target): graph-captured vs eager is this step's input; inside a capture the `.available` checks
        # answer whether this row count's variant was compiled (or ran on this stream) at warm-up.
        defer = (
            self._coeff_stream is not None
            and do_multi_stream()
            and hc_boundary.available(
                n, self.dim, with_post, self.sinkhorn, deferred=True, mxfp8=mx
            )
        )
        if with_post and hc_mega_boundary.available(n, self.dim):
            # 1024+ rows: DeepGEMM's one-launch boundary, which also writes the q_a | kv GEMM's MXFP8 input
            out = hc_mega_boundary(
                x_prev,
                residual,
                post_prev,
                comb_prev,
                pre_mix,
                fn,
                scale,
                base,
                norm,
                *args,
                mxfp8=mx,
            )
            return out + ((None,) if mxfp8 is False else ()) + (None,)
        if defer or hc_boundary.available(n, self.dim, with_post, self.sinkhorn, mxfp8=mx):
            side = (self._coeff_stream, *self._events[which]) if defer else None
            out = hc_boundary(
                x_prev,
                residual,
                post_prev,
                comb_prev,
                pre_mix,
                fn,
                bw,
                scale,
                base,
                norm,
                *args,
                mxfp8=mx,
                sinkhorn_side=side,
            )
            out = out + (None,) if mxfp8 is False else out
            return out + (side[2] if defer else None,)
        if x_prev is not None:
            residual = hc_post_mapping(x_prev, residual, post_prev, comb_prev)
        pre, post, comb, h = hc_pre_mapping(residual, pre_mix, fn, scale, base, norm, *args)
        return (residual, pre, post, comb, h) + ((None,) if mxfp8 is not None else ()) + (None,)

    def _split_boundary(
        self,
        which,
        x_prev,
        residual,
        post_prev,
        comb_prev,
        pre_mix,
        mxfp8=False,
        residual_after_wait=False,
    ):
        """Critical half of a split boundary -> (residual, normalized input, its MXFP8 copy or None); the kernel reads
        `residual` after its dependency wait with `residual_after_wait`."""
        norm = self.attn_norm if which == "attn" else self.ffn_norm
        if x_prev is None:
            post_prev = comb_prev = None
        if isinstance(x_prev, MegaMoePolledRows):  # (`_ffn` polls only steps the fold takes)
            res, h, h_mx = hc_polled_fold(
                x_prev.cells,
                x_prev.topk_ids,
                x_prev.num_experts,
                x_prev.shared,
                residual,
                post_prev,
                comb_prev,
                pre_mix,
                norm,
                self.norm_eps,
            )
            return res, h, (h_mx if mxfp8 else None)
        out = hc_post_collapse_norm(
            x_prev,
            residual,
            post_prev,
            comb_prev,
            pre_mix,
            norm,
            self.norm_eps,
            mxfp8=mxfp8,
            residual_after_wait=residual_after_wait and x_prev is not None,
        )
        return out if mxfp8 else (*out, None)

    def publish_global(self, residual: torch.Tensor, pre_mix: torch.Tensor, ctx) -> None:
        """Bounded-replay boundary (stock's `prepare_ced_global_kv`): publish every row's compressed KV and index keys
        before the rows are narrowed to the final window."""
        h = self._boundary("attn", None, residual, None, None, pre_mix)[4]
        self.attn.publish_global(h, ctx)

    def idle(self, counts) -> None:
        """A rank with no row in the decoder half still joins its peers' expert collectives."""
        self.moe(self.attn_norm.new_empty(0, self.dim), counts)

    def forward(
        self,
        st: _HcState,
        ctx,
        attn_metadata,
        engram_ids,
        spec_metadata=None,
        engram_round=None,
        engram_pre=None,
        capture_rows=None,
    ) -> _HcState:
        """`st` -> the state after this layer; `capture_rows`: in a bounded replay's decoder half, the step rows the
        state's rows are (the draft's captures go there)."""
        st.wait_coefficients()
        residual, pre_mix = st.residual, st.pre_mix
        deferred = st.deferred
        if self.engram is not None:
            projected = None
            # MV2-EXCEPTION(target): the projection forks to the Engram stream only in a graph's multi-stream scope
            if (
                deferred
                and engram_round is not None
                and self.engram.stream is not None
                and residual.shape[0] <= _ENGRAM_BESIDE_MAX_ROWS
                and do_multi_stream()
            ):
                # the lookup rows' projection (no stream input) runs beside the stream's materialization
                projected = self.engram.project_beside(
                    attn_metadata.all_rank_num_tokens, engram_round
                )
            if deferred:  # the engram reads and rewrites the materialized stream (its exchange is no PDL launch)
                residual = hc_post_mapping(_post_mapping_input(st), residual, st.post, st.comb)
                deferred = False
            residual = self.engram(
                residual,
                engram_ids[:, self.engram.hash_index],
                attn_metadata.all_rank_num_tokens,
                engram_round,
                None if engram_pre is None else engram_pre.get(self.engram.hash_index),
                projected=projected,
            )
        split = self._split(residual.shape[0], post_update=deferred)
        ffn_split = self._split(residual.shape[0], ffn=True)
        a_event = None
        if split:
            x_prev = st.reduced_x_prev(keep_pair=True) if deferred else None
            residual, h, h_mx = self._split_boundary(
                "attn",
                x_prev,
                residual,
                st.post,
                st.comb,
                pre_mix,
                mxfp8=residual.shape[0] > SMALL_M_ROWS,
            )
            a_pre, a_post, a_comb, a_event = self._coefficients("attn", residual)
        else:
            x_prev = st.reduced_x_prev() if deferred else None
            # past the low-M kernel's rows the boundary also writes the q_a | kv GEMM's MXFP8 input
            residual, a_pre, a_post, a_comb, h, h_mx, a_event = self._boundary(
                "attn",
                x_prev,
                residual,
                st.post,
                st.comb,
                pre_mix,
                mxfp8=residual.shape[0] > SMALL_M_ROWS,
            )
        capture_done = None
        if spec_metadata is not None and spec_metadata.is_layer_capture(self.layer_idx):
            # the draft reads the stream entering its target layers, captured beside the attention where it can be
            on_side = getattr(spec_metadata, "capture_on_side_stream", None)
            rows = {} if capture_rows is None else {"row_indices": capture_rows}
            if on_side is not None:
                capture_done = on_side(self.layer_idx, residual.flatten(1), **rows)
            else:
                spec_metadata.maybe_capture_hidden_states(
                    self.layer_idx, residual.flatten(1), **rows
                )
        # MV2-EXCEPTION(target): a split FFN entry of a K-plane row count (a load-time boundary) takes the attention's
        # O-B (`ob_mhc_kplane`); whether the boundary splits is the capture's (`_split`)
        defer_ob = (
            ffn_split and OB_MHC_KPLANE_MIN_ROWS <= residual.shape[0] <= OB_MHC_KPLANE_MAX_ROWS
        )
        # the attention output, or (`defer_ob`, where the attention takes it) its O-A latent
        x_attn = self.attn(h, ctx, h_mx, defer_ob=defer_ob)
        if capture_done is not None:
            torch.cuda.current_stream().wait_event(capture_done)
        f_event = None
        if ffn_split:
            if a_event is not None:
                torch.cuda.current_stream().wait_event(a_event)
            # after a single-pass attention entry the kernel reads the residual after its dependency wait
            if isinstance(x_attn, tuple):  # the O-A latent: O-B on FP32 K-planes, then the boundary
                residual, h = ob_mhc_kplane(
                    x_attn[0], x_attn[1], self.attn.wo_b, self.attn.sw["o_b"], self.attn.alpha,
                    residual, a_post, a_comb, a_pre, self.ffn_norm, self.norm_eps,
                    residual_after_wait=not split,
                )  # fmt: skip
            else:
                residual, h, _ = self._split_boundary(
                    "ffn", x_attn, residual, a_post, a_comb, a_pre, residual_after_wait=not split
                )
            f_pre, f_post, f_comb, f_event = self._coefficients("ffn", residual)
        else:
            if (
                a_event is not None
            ):  # the attention boundary's comb is finished on the coefficient stream
                torch.cuda.current_stream().wait_event(a_event)
            residual, f_pre, f_post, f_comb, h, f_event = self._boundary(
                "ffn", x_attn, residual, a_post, a_comb, a_pre
            )
        x = self._ffn(h, attn_metadata.all_rank_num_tokens)
        # Leave the FFN output and its post update to the next boundary (or the stream close).
        return _HcState(residual, f_pre, f_post, f_comb, x, coeff_event=f_event)


def _step_positions(attn_metadata, position_ids, n: int) -> torch.Tensor:
    """The step's positions `[n]` int32: a generation step's live CSA2 positions (refreshed on the device before the
    model, as stock's CSA2 layers read them), else `position_ids`."""
    live = getattr(attn_metadata, "csa2_positions", None)
    if isinstance(live, torch.Tensor) and getattr(attn_metadata, "num_contexts", 1) == 0:
        assert live.dtype == torch.int32 and live.numel() >= n, (
            "the CSA2 metadata's positions cover the step's rows"
        )
        return live[:n]
    return position_ids.reshape(-1).to(torch.int32).contiguous()


class ModelingV2Core(DecoderModel):
    supports_prefill_cuda_graph = False  # context steps run eagerly (`PrefillTarget` asserts it)

    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        csa2_mxfp8_gemm_tune_rows(
            csa2_mxfp8_graph_rows(model_config)
        )  # CUDA-graph step rows: MXFP8 GEMM tactics tuned at warm-up
        # the DSpark draft's MXFP8 LM head rows (graph batch x block), tuned at warm-up as the engine tunes them
        spec = getattr(model_config, "spec_config", None)
        block = (
            int(getattr(spec, "block_size", None) or getattr(spec, "max_draft_len", 0) or 0)
            if spec is not None
            else 0
        )
        graphs = getattr(model_config, "cuda_graph_batch_sizes", None) or ()
        self._head_tune_rows = tuple(sorted({int(b) * block for b in graphs})) if block else ()
        cfg = model_config.pretrained_config
        self.cfg = cfg
        self.mapping = model_config.mapping
        self.hc = cfg.hc_mult
        self.norm_eps = cfg.rms_norm_eps
        # the checkpoint directory: Engram's tokenizer and the node-shared table key
        self.checkpoint_dir = checkpoint_dir(model_config)
        self.aux_stream_dict = {k: torch.cuda.Stream() for k in AuxStreamType}
        # stock's `DeepseekV4Model.embed_tokens` (`use_masked_embedding_kernel=True`)
        self.embed_tokens = token_embedding_create(
            cfg.vocab_size, cfg.hidden_size, torch.bfloat16, masked_kernel=True
        )
        slots = {lid: i for i, lid in enumerate(cfg.engram_layer_ids)}
        # Every layer's MoE is the MegaMoE one (`moe_config.backend: MEGAMOE_CUTEDSL`, which routing requires).
        self.mega_cfg = resolve_megamoe_config(model_config, cfg)
        self.mega_build = None
        self.layers = nn.ModuleList(
            [
                _Layer(model_config, i, self.aux_stream_dict, slots.get(i), self.mega_cfg)
                for i in range(cfg.num_hidden_layers)
            ]
        )
        self.norm = nn.Parameter(
            torch.ones(cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.engram_hash: Optional[EngramHash] = None
        self.engram_exchange = (
            None  # the attention-DP peer-memory exchange (`_engram_exchange_setup`), or None
        )
        self._engram_stream: Optional[torch.cuda.Stream] = None  # the exchange's pushes
        # the Engram look-back ring per request row; a request keeps its row until the engine releases it
        self.engram_slots: Optional[EngramHistorySlots] = None
        self._prev_reqs = 0
        self._prev_ids = None  # the request ids `on_step` last placed in `req_slot`, in row order
        self._recovery = None  # this step's Encoder recovery `(hist_end, floor)` per request (`csa2_encoder_recovery`)
        self._recovery_logged = False
        self._staging = {}  # pinned host staging of `on_step`'s uploads (`copy_host_to_device`)
        # `_uniform_rows` constants: every CUDA-graph shape, and the latest `_EAGER_ROWS_CACHED` eager shapes
        self._rows_cache: dict = {}
        self._eager_rows_cache: "collections.OrderedDict" = collections.OrderedDict()
        self._fwd_stream: Optional[torch.cuda.Stream] = (
            None  # the stream the forward runs on (set by the first forward)
        )
        self._prefill = PrefillTarget()
        self._decode = DecodeTarget()
        # bounded decoder replay, stock's policy (the executor reads these names)
        self.decoder_replay_split, self.decoder_replay_window = csa2_replay_policy(
            cfg, model_config, captures=True
        )
        self.ced_kv_precompute = self.decoder_replay_split is not None

    # ---- weights: see weights.py ---------------------------------------------------
    def load(self, weights: dict) -> None:
        attach_build(
            self
        )  # collective: every bucket's symmetric regions, before any weight and any graph capture
        _weights.load(self, weights)
        prime(self)  # collective: compile and fence every bucket's kernel with zero rows

    def post_load(self) -> None:
        for layer in self.layers:
            layer.post_load()
            if layer.engram is not None:
                layer.engram.table.post_load_weights()  # an importer of a node-shared table waits for its owner
        logger.info(
            "modeling_v2 deepseek_v41 engram config: "
            + ", ".join(
                f"{k}={getattr(self.cfg, k, '<missing>')!r}"
                for k in (
                    "engram_layer_ids",
                    "engram_vocab_size",
                    "engram_num_embeddings",
                    "engram_max_ngram_size",
                    "engram_n_heads",
                    "engram_head_dim",
                    "engram_pad_token_id",
                    "engram_compressed_vocab_size",
                )
            )  # fmt: skip
        )
        self.engram_hash = EngramHash(self.cfg, self.checkpoint_dir, torch.device("cuda"))
        self._engram_exchange_setup()
        dev = torch.device("cuda")
        c = self.cfg
        rs = c.rope_scaling
        n_pos = c.max_position_embeddings
        # the engine's [positions, rope dims] fp32 tables
        self.rope = {
            0: csa2_stock_rope_table(
                csa2_rope_table(
                    c.qk_rope_head_dim,
                    n_pos,
                    0,
                    c.rope_theta,
                    rs["factor"],
                    rs["beta_fast"],
                    rs["beta_slow"],
                    dev,
                )
            ),
            1: csa2_stock_rope_table(
                csa2_rope_table(
                    c.qk_rope_head_dim,
                    n_pos,
                    rs["original_max_position_embeddings"],
                    c.compress_rope_theta,
                    rs["factor"],
                    rs["beta_fast"],
                    rs["beta_slow"],
                    dev,
                )
            ),
        }
        self.engram_slots = EngramHistorySlots(_RING, self.engram_hash.pad_id, _MAX_REQS, dev)
        self._prev_ids = None  # a fresh buffer: the next `on_step` writes every row

    def _engram_exchange_setup(self) -> None:
        """The engine's peer-memory Engram exchange (`engram_adp_exchange_create`), built once, collectively: engines of
        at most `_ENGRAM_EXCHANGE_MAX_ROWS` rows per rank with head-sharded tables; others keep the all-gather path."""
        if self.engram_exchange is not None:
            return
        m = self.mapping
        engrams = [layer.engram for layer in self.layers if layer.engram is not None]
        if not engrams:
            return
        capacity = int(getattr(self.model_config, "max_num_tokens", 0) or 0)
        reason = None
        if not 0 < capacity <= _ENGRAM_EXCHANGE_MAX_ROWS:
            reason = f"max_num_tokens {capacity} outside (0, {_ENGRAM_EXCHANGE_MAX_ROWS}]"
        elif len(engrams) > 2 or [e.hash_index for e in engrams] != list(range(len(engrams))):
            reason = f"{len(engrams)} engram layers (supported: 1 or 2, in hash order)"
        elif not all(
            e.table.shard_heads and e.group_start == engrams[0].group_start for e in engrams
        ):
            reason = "the engram tables are not head shards of one exchange group"
        if reason is not None:
            logger.info(f"modeling_v2 deepseek_v41 engram ADP exchange off: {reason}")
            return
        e0 = engrams[0]
        exchange = engram_adp_exchange_create(
            m, e0.group_start, e0.group_size, capacity, e0.cols, e0.head_dim, len(engrams)
        )
        # (routing checked MNNVL: only a failed peer-buffer setup is None)
        if exchange is None:
            logger.info(
                "modeling_v2 deepseek_v41 engram ADP exchange off: no peer memory (IPC or MNNVL)"
            )
            return
        self.engram_exchange = exchange
        self._engram_stream = torch.cuda.Stream()
        for e in engrams:
            e.exchange = exchange
            e.push_event = torch.cuda.Event()
            e.stream = self._engram_stream
        logger.info(
            f"modeling_v2 deepseek_v41 engram ADP exchange: groups of {e0.group_size} of {m.tp_size} ranks, "
            f"{capacity} rows per rank, {len(engrams)} layers"
        )

    def _engram_exchange_launch(self, engram_ids: torch.Tensor, attn_metadata):
        """This forward's exchange round, or None (no exchange, or a rank past its capacity): the hashes go out on this
        stream; each layer's push runs on the Engram stream and records the event its receive waits for."""
        ex = self.engram_exchange
        counts = attn_metadata.all_rank_num_tokens
        if not engram_adp_takes(ex, counts):
            return None
        engrams = [layer.engram for layer in self.layers if layer.engram is not None]
        e0 = engrams[0]
        hashes = [engram_ids[:, e.hash_index] for e in engrams]
        round_ = engram_adp_exchange_hashes(
            ex, hashes, list(counts[e0.group_start : e0.group_start + e0.group_size])
        )
        caller, stream = torch.cuda.current_stream(), self._engram_stream
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            for e in engrams:
                engram_adp_push(ex, round_, e.hash_index, e.table)
                e.push_event.record()
        round_.gathered.record_stream(stream)
        round_.counts.record_stream(stream)
        return round_

    def _engram_precompute(self, engram_ids: torch.Tensor, attn_metadata):
        """Without an exchange round: every Engram layer's lookup launched at the start of the forward
        (`_Engram.precompute`) -> {hash index: precompute}, or None without head-sharded tables."""
        engrams = [layer.engram for layer in self.layers if layer.engram is not None]
        if not engrams or not all(e.table.shard_heads for e in engrams):
            return None
        stream = self.aux_stream_dict[AuxStreamType.EngramPrecompute]
        return {
            e.hash_index: e.precompute(
                engram_ids[:, e.hash_index], attn_metadata.all_rank_num_tokens, stream
            )
            for e in engrams
        }

    @property
    def hist(self) -> torch.Tensor:
        return self.engram_slots.hist

    @property
    def req_slot(self) -> torch.Tensor:
        return self.engram_slots.req_slot

    def release_request_state(self, request_id: int) -> None:
        """Engine hook (completion, cancellation): the request's look-back row is free; the next `on_step` re-places
        every row."""
        if self.engram_slots is not None:
            self.engram_slots.release(request_id)
        self._prev_ids = None

    def on_step(self, scheduled_requests, kvm) -> None:
        """Engine hook, outside graph capture: a history slot for every request of the step, seeded with its look-back
        tokens when the request is new to this engine (later steps maintain the ring on the device)."""
        reqs = list(scheduled_requests.context_requests) + list(
            scheduled_requests.generation_requests
        )
        # every request the rank can hold has a row (stock's history never drops an active request's tokens)
        self.engram_slots.reserve(int(getattr(kvm, "max_batch_size", 0) or 0))
        ids = [r.py_request_id for r in reqs]
        if ids == self._prev_ids:
            return  # the same requests in the same rows: their slots are on the device already
        self._prev_ids = ids
        live = set(ids)
        look = self.cfg.engram_max_ngram_size - 1
        slots, seed_slot, seed_pos, seed_tok = [], [], [], []
        for r in reqs:
            rid = r.py_request_id
            s, new = self.engram_slots.acquire(rid, live)
            if new:
                if getattr(r, "is_context_init_state", False):
                    # an Encoder replay recomputes its historical rows first: the step starts at the replay start
                    p0 = int(
                        getattr(r, "context_current_position", 0)
                    ) - csa2_encoder_replay_tokens(r)
                else:
                    p0 = r.get_num_tokens(0) - 1
                # only the look-back tokens (`get_tokens` would marshal the whole history)
                lo = max(0, p0 - look)
                toks = r.get_tokens_range(0, lo, p0) if p0 > lo else []
                for k, pos in enumerate(range(lo, p0)):
                    seed_slot.append(s)
                    seed_pos.append(pos % _RING)
                    seed_tok.append(int(toks[k]))
            slots.append(s)
        dev = self.hist.device
        # one upload through reused pinned staging: the rows' slots, then new requests' seeds (ring index, token id)
        n, k = max(len(slots), self._prev_reqs), len(seed_slot)
        host = np.full(n + 2 * k, self.engram_slots.dummy, dtype=np.int64)
        host[: len(slots)] = slots
        if k:
            host[n : n + k] = np.asarray(seed_slot, dtype=np.int64) * _RING + np.asarray(
                seed_pos, dtype=np.int64
            )
            host[n + k :] = seed_tok
        buf = torch.empty(n + 2 * k, dtype=torch.int64, device=dev)
        copy_host_to_device(self._staging, ("on_step", dev), buf, torch.from_numpy(host))
        self.req_slot[:n].copy_(buf[:n])
        if k:
            self.hist.view(-1).index_copy_(
                0, buf[n : n + k], self.engram_hash.token_map[buf[n + k :]].to(self.hist.dtype)
            )
        self._prev_reqs = len(slots)

    # ---- forward -------------------------------------------------------------------
    def _select_target(self, step: "_Step", attn_metadata) -> "PrefillTarget | DecodeTarget":
        """`DecodeTarget` for generation-only steps (lengths on the device, CUDA-graph safe), else `PrefillTarget`."""
        # a step on CUDA-graph metadata (a graph's warm-up and capture) is decode at any width
        graph = bool(getattr(attn_metadata, "is_cuda_graph", False))
        decode = getattr(attn_metadata, "num_contexts", 1) == 0 and (
            step.n <= _PAGED_MAX_ROWS or graph
        )
        return self._decode if decode else self._prefill

    def forward(
        self,
        attn_metadata,
        input_ids=None,
        position_ids=None,
        inputs_embeds=None,
        lora_params=None,
        **kwargs,
    ) -> torch.Tensor:
        if lora_params is not None:  # as the built-in model's attention: no LoRA
            raise NotImplementedError("the DeepSeek-V4.1 modeling_v2 targets do not implement LoRA")
        # Encoder recovery (stock's CED replay), consumed only after the forward succeeds
        requests = kwargs.get("context_requests")
        self._recovery = csa2_encoder_recovery(requests, len(attn_metadata.seq_lens))
        if self._recovery is not None and not self._recovery_logged and any(self._recovery[0]):
            self._recovery_logged = True
            hist = sum(csa2_encoder_replay_tokens(r) for r in requests)
            logger.info(
                f"DeepSeek-V4.1 dep Encoder recovery engaged: {hist} historical rows recomputed in this step"
            )
        try:
            out = self._forward(
                attn_metadata, input_ids, position_ids, inputs_embeds, lora_params, **kwargs
            )
        finally:
            self._recovery = None
        if requests:
            csa2_complete_encoder_replay(requests)
        return out

    def _forward(
        self, attn_metadata, input_ids, position_ids, inputs_embeds, lora_params, **kwargs
    ) -> torch.Tensor:
        assert input_ids is not None, "the raw token ids (the Engram hashes them)"
        assert inputs_embeds is None, "the dep16 target serves text only"
        # MV2-EXCEPTION(modelcore): these need the engine's warm-up (autotuner pass, graph sizes), which runs after
        # load; each works once, on the first eager forward that can.
        csa2_mxfp8_gemm_prewarm(input_ids.device)
        hc_mega_boundary_prewarm(input_ids.device, self.cfg.hidden_size)
        hc_boundary_prewarm(
            input_ids.device, self.cfg.hidden_size, self.cfg.hc_sinkhorn_iters, self.cfg.hc_mult
        )
        csa2_mxfp8_tune_engine_gemm(
            input_ids.device, self.cfg.vocab_size, self.cfg.hidden_size, self._head_tune_rows
        )
        csa2_mxfp8_agree_tactics()  # after the tuning pass, before the graphs: every rank on the majority's tactics
        n = input_ids.shape[0]
        positions = _step_positions(attn_metadata, position_ids, n)
        seq_lens = attn_metadata.seq_lens
        seq_lens = seq_lens.tolist() if hasattr(seq_lens, "tolist") else list(seq_lens)
        nreq = len(seq_lens)
        dev = input_ids.device
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing:
            self._fwd_stream = torch.cuda.current_stream()
        uniform = len(set(seq_lens)) == 1
        if uniform:  # uniform (generation, CUDA graph): no host data baked in
            L = seq_lens[0]
            graph = capturing or bool(getattr(attn_metadata, "is_cuda_graph", False))
            tok_req, idx_in = self._uniform_rows(n, L, dev, capturing, graph)
            cs = positions - idx_in
            ce = cs + L
            bounds = [(r * L, (r + 1) * L) for r in range(nreq)]
        else:
            total = int(sum(seq_lens))
            idx = np.concatenate(
                [np.repeat(np.arange(nreq), seq_lens), np.full(n - total, nreq - 1)]
            ).astype(np.int64)
            lens = np.concatenate(
                [np.repeat(seq_lens, seq_lens), np.ones(n - total, dtype=np.int64)]
            )
            starts = np.concatenate([[0], np.cumsum(seq_lens)])
            # pinned, asynchronous uploads: a mixed-length generation step reads nothing back from the device
            tok_req = maybe_pin_memory(torch.from_numpy(idx)).to(dev, non_blocking=True)
            first = maybe_pin_memory(torch.from_numpy(starts[:-1].astype(np.int64))).to(
                dev, non_blocking=True
            )
            cs = positions[first][tok_req]
            ce = cs + maybe_pin_memory(torch.from_numpy(lens)).to(dev, non_blocking=True).to(
                positions.dtype
            )
            bounds = [(int(starts[r]), int(starts[r + 1])) for r in range(nreq)]
        step = _Step(
            n=n, nreq=nreq, positions=positions, tok_req=tok_req, cs=cs, ce=ce, bounds=bounds,
            uniform=uniform, capturing=capturing,
        )  # fmt: skip
        return self._select_target(step, attn_metadata).forward(
            self, step, attn_metadata, input_ids, **kwargs
        )

    def _uniform_rows(self, n: int, L: int, dev, capturing: bool, graph: bool = True):
        """(request row `[n]` int64, index in the request `[n]` int32) of `n // L` requests of `L` rows: constants built
        once per shape outside capture, kept for every graph shape and the latest `_EAGER_ROWS_CACHED` eager ones."""
        key = (n, L)
        rows = self._rows_cache.get(key)
        if rows is None and not graph:
            rows = self._eager_rows_cache.get(key)
            if rows is not None:
                self._eager_rows_cache.move_to_end(key)
        if rows is None:
            r = torch.arange(n, device=dev)
            rows = (r // L, (r % L).to(torch.int32))
            if graph and not capturing:
                self._rows_cache[key] = rows
            elif not capturing:
                self._eager_rows_cache[key] = rows
                while len(self._eager_rows_cache) > _EAGER_ROWS_CACHED:
                    self._eager_rows_cache.popitem(last=False)
        return rows

    def _run_layers(
        self, step: "_Step", ctx: StepCtx, attn_metadata, input_ids, **kwargs
    ) -> torch.Tensor:
        """Embedding, the 40 Hyper-Connection layers and the final norm; `ctx` fixes how the
        indexer reads its keys (exact span per request, or device-side lengths)."""
        positions, n = step.positions, step.n
        eh = self.engram_hash
        if n <= ENGRAM_HASH_MAX_ROWS:  # the fused hash at decode sizes
            engram_ids = engram_lookback_hash(
                input_ids.contiguous(),
                positions,
                step.tok_req,
                self.req_slot,
                eh.token_map,
                self.hist,
                eh.mults,
                eh.primes,
                eh.pad_id,
            )
        else:
            engram_ids = eh.lookback(
                input_ids, positions, self.req_slot[step.tok_req].long(), self.hist
            )
        engram_round = self._engram_exchange_launch(engram_ids, attn_metadata)
        engram_pre = (
            self._engram_precompute(engram_ids, attn_metadata) if engram_round is None else None
        )
        h = token_embedding(self.embed_tokens, input_ids)
        # the stream's hc copies and the entry pre-mix (1, 0, ...), one launch
        x, pre_mix = hc_entry(h, self.hc)
        spec_metadata = kwargs.get("spec_metadata")
        if hasattr(spec_metadata, "context_capture_lens"):
            spec_metadata.context_capture_lens = None
        plan = csa2_step_replay_plan(
            self,
            attn_metadata,
            bool(kwargs.get("all_token_states_required", True)),
            kwargs.get("context_requests"),
        )
        st = _HcState(x, pre_mix)
        rows = None  # the step rows the decoder half runs, when the replay compacts them
        saved_counts = attn_metadata.all_rank_num_tokens
        try:
            for li, layer in enumerate(self.layers):
                if plan is not None and li == self.decoder_replay_split:
                    st, ctx, rows = self._enter_decoder(layer, st, ctx, plan, attn_metadata)
                    if (
                        rows is not None and rows.numel() == 0
                    ):  # no row of this rank runs the decoder half
                        counts = attn_metadata.all_rank_num_tokens
                        if sum(
                            int(c) for c in counts
                        ):  # (no rank has one: every rank skips it, as stock)
                            for idle in self.layers[li:]:
                                idle.idle(counts)
                        out = h.new_zeros(n, h.shape[-1])
                        break
                st = layer(
                    st,
                    ctx,
                    attn_metadata,
                    engram_ids,
                    spec_metadata,
                    engram_round,
                    engram_pre,
                    rows,
                )
            else:
                out = self._close(st)
        finally:
            attn_metadata.all_rank_num_tokens = saved_counts
        if plan is not None and hasattr(spec_metadata, "context_capture_lens"):
            spec_metadata.context_capture_lens = tuple(
                int(v) for v in plan.replay_seq_lens[: attn_metadata.num_contexts]
            )
        if rows is None or rows.numel() == 0:
            return out
        return out.new_zeros(n, out.shape[-1]).index_copy_(0, rows, out)

    def _close(self, st: _HcState) -> torch.Tensor:
        """The stream's collapse and the final norm."""
        rows = st.x_prev
        if isinstance(rows, MegaMoePolledRows):
            # the last FFN's polled rows, its post update and the collapse in one launch
            st.wait_coefficients()
            h = hc_polled_close(
                rows.cells, rows.topk_ids, rows.num_experts, rows.shared, st.residual, st.post,
                st.comb, st.pre_mix,
            )  # fmt: skip
            return flashinfer_rmsnorm(h, self.norm, self.norm_eps)
        x = self._resolve(st, keep_pair=True)
        # one launch: the engine's collapse
        h = hc_collapse(x, st.pre_mix) if x.is_contiguous() else hc_pre(x, st.pre_mix)
        return flashinfer_rmsnorm(h, self.norm, self.norm_eps)

    def _resolve(self, st: _HcState, keep_pair: bool = False) -> torch.Tensor:
        """The stream materialized (a deferred FFN post update applied); with `keep_pair` the post mapping's launch adds
        an FFN's (routed, shared) pair."""
        st.wait_coefficients()
        x = st.residual
        if st.deferred:
            x_prev = _post_mapping_input(st) if keep_pair else st.reduced_x_prev()
            x = hc_post_mapping(x_prev, x, st.post, st.comb)
        return x

    def _enter_decoder(self, layer, st: _HcState, ctx: StepCtx, plan, attn_metadata):
        """The bounded-replay boundary (stock's `_enter_bounded_replay`) -> (state, ctx, kept rows or None): every rank
        adopts the decoder row counts; a rank whose rows or floors change publishes every row and keeps the plan's."""
        if plan.replay_all_rank_num_tokens is not None:
            attn_metadata.all_rank_num_tokens = plan.replay_all_rank_num_tokens
        if not plan.updates_local_metadata:
            return st, ctx, None
        st.wait_coefficients()
        x = st.residual
        if st.deferred:
            x = hc_post_mapping(st.reduced_x_prev(), x, st.post, st.comb)
        pre_mix, dev = st.pre_mix, x.device
        layer.publish_global(x, pre_mix, ctx)
        floors = maybe_pin_memory(torch.tensor(plan.swa_floors, dtype=torch.int32)).to(
            dev, non_blocking=True
        )
        if (
            not plan.replays_local_tokens
        ):  # every row is kept; the floors still hide window rows of earlier chunks
            dctx = dataclasses.replace(ctx, published=True, floor=floors[ctx.rid])
            return _HcState(x, pre_mix), dctx, None
        lens = [int(v) for v in plan.replay_seq_lens.tolist()]
        rows = plan.rows.to(dev, non_blocking=True).to(torch.int64)
        x, pre_mix = x.index_select(0, rows), pre_mix.index_select(0, rows)
        if rows.numel() == 0:
            return _HcState(x, pre_mix), ctx, rows
        pos, rid, ce = (
            ctx.pos.index_select(0, rows),
            ctx.rid.index_select(0, rows),
            ctx.ce.index_select(0, rows),
        )
        begin = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
        first = maybe_pin_memory(torch.from_numpy(np.repeat(begin, lens))).to(
            dev, non_blocking=True
        )
        segs = [
            (int(begin[r]), int(begin[r]) + lens[r], r, span)
            for _, _, r, span in ctx.segs
            if lens[r] > 0
        ]
        nctx = -1 if ctx.nctx < 0 else int(sum(lens[: attn_metadata.num_contexts]))
        dctx = dataclasses.replace(
            ctx, pos=pos, rid=rid, cs=pos.index_select(0, first), ce=ce, segs=segs, topk=None, cands=None, nctx=nctx,
            published=True, floor=floors[rid],
        )  # fmt: skip
        return _HcState(x, pre_mix), dctx, rows

    def _step_ctx(self, step: "_Step", attn_metadata, segs, paged: bool) -> StepCtx:
        swa = engine_swa_tables(attn_metadata, self.cfg.num_hidden_layers)
        return StepCtx(
            pos=step.positions, rid=step.tok_req, cs=step.cs, ce=step.ce, segs=segs,
            kvm=KvPools(attn_metadata.kv_cache_manager, swa), rope=self.rope,
            nreq=step.nreq, paged=paged, uniform=step.uniform,
            rows=None if step.uniform or not paged else tuple(b - a for a, b in step.bounds),
            nctx=-1 if paged else int(getattr(attn_metadata, "num_ctx_tokens", -1)),
        )  # fmt: skip


@dataclass
class _Step:
    """The step's token -> request bookkeeping, built once by `ModelingV2Core.forward`."""

    n: int
    nreq: int
    positions: torch.Tensor  # [n] int32 absolute positions
    tok_req: torch.Tensor  # [n] request row of each token
    cs: torch.Tensor  # [n] first position of the token's request in this step
    ce: torch.Tensor  # [n] one past its last position
    bounds: Sequence  # (first token, one past the last) per request
    uniform: bool  # every request has the same number of tokens
    capturing: bool  # inside CUDA-graph capture


def _context_spans(step: "_Step", attn_metadata) -> list:
    """One past each request's last position: from the host's cached lengths for a context-only step, else read back
    from the positions (the engine corrects them on the device, so the host's lengths can lag)."""
    cached = getattr(
        getattr(attn_metadata, "kv_cache_params", None), "num_cached_tokens_per_seq", None
    )
    nreq = len(step.bounds)
    if (
        cached is not None
        and len(cached) >= nreq
        and getattr(attn_metadata, "num_contexts", -1) == nreq
    ):
        return [int(cached[r]) + (b - a) for r, (a, b) in enumerate(step.bounds)]
    return (torch.stack([step.positions[b - 1] for _, b in step.bounds]).long() + 1).tolist()


def _static_eplb(feature: MoeLoadBalancer) -> bool:
    """Static EPLB: the MegaMoE layers take their slots from the engine's placement and join the warmup placement
    controller (`megamoe.py`)."""
    return feature.mode == "static"


@MoeLoadBalancer.supported(when=_static_eplb)
@PrefillCudaGraph.supported(when=lambda _: False, warning_if_not_support=True)
class PrefillTarget:
    """The general case: context rows (chunks), a mixed batch, or any step too wide for the paged indexer."""

    def forward(
        self, core: ModelingV2Core, step: _Step, attn_metadata, input_ids, **kwargs
    ) -> torch.Tensor:
        assert not step.capturing, "only generation steps are captured"
        spans = _context_spans(step, attn_metadata)
        segs = [(a, b, r, int(spans[r])) for r, (a, b) in enumerate(step.bounds)]
        ctx = core._step_ctx(step, attn_metadata, segs=segs, paged=False)
        if (
            core._recovery is not None
        ):  # Encoder recovery: SWA reads from the recovery floor, history unpublished
            swa_read_floor = int(core._recovery[1][0]) if len(segs) == 1 else 0
            ends, floors = core._recovery
            floor = maybe_pin_memory(torch.tensor(floors, dtype=torch.int32)).to(
                step.positions.device, non_blocking=True
            )
            ctx = dataclasses.replace(
                ctx,
                swa_read_floor=swa_read_floor,
                floor=floor[ctx.rid],
                hist_end=ends if any(ends) else None,
            )
        return core._run_layers(step, ctx, attn_metadata, input_ids, **kwargs)


@MoeLoadBalancer.supported(when=_static_eplb)
@PrefillCudaGraph.supported(when=lambda _: False, warning_if_not_support=True)
class DecodeTarget:
    """Generation-only steps: lengths stay on the device (CUDA-graph safe), paged indexer kernel."""

    def forward(
        self, core: ModelingV2Core, step: _Step, attn_metadata, input_ids, **kwargs
    ) -> torch.Tensor:
        ctx = core._step_ctx(step, attn_metadata, segs=[], paged=True)
        return core._run_layers(step, ctx, attn_metadata, input_ids, **kwargs)


_GEN_JOIN_EVERY = 4  # new requests join every 4th scheduling pass, on the same steps on every rank
# 60 s between device-memory reads of the iteration stats (a slow read stalls every rank)
_MEM_STATS_REFRESH_S = 60.0


class ModelingV2DeepseekV41FlashNvfp4Sm107Dep16(
    SpecDecOneEngineForCausalLM[ModelingV2Core, PretrainedConfig]
):
    #: The step targets ``_select_target`` hands the steps to.
    step_targets = (PrefillTarget, DecodeTarget)
    #: The DSpark draft's routed experts are the engine's MoE layers (``create_moe``): a draft ``moe_tactic`` may pin
    #: only the MegaMoE CuteDSL kernels on their MXFP4 weights as loaded; every other draft tactic is declined.
    draft_moe_impls_honored = frozenset({"trtllm.cutedsl.mega_moe_mxf8f6f4.w4a8_mxfp4_mxfp8"})

    @property
    def runtime_hooks(self) -> RuntimeHooks:
        """The built-in step hooks (the speculative set with DSpark) and this target's generation-server fields, which
        `RuntimeHooks` documents (the `dataclasses.replace` call below sets them)."""
        spec_config = getattr(self, "spec_config", None)
        return dataclasses.replace(
            step_hooks(spec_config),
            decode_batch_at_graph_cap=True,
            disagg_gen_join_every=_GEN_JOIN_EVERY,
            executor_thread_pin_cores=1,
            iteration_stats_mem_refresh_s=_MEM_STATS_REFRESH_S,
            iteration_timing_one_event=True,
            merge_tuned_tactics_across_ranks=True,
            **steady_decode_hooks(spec_config),
            lean_request_loops=True,
            postproc_frozen_heap_gc=True,
            warmup_placement_side_upload=True,
        )

    def __init__(self, model_config: ModelConfig):
        # what routing declines, for a construction routing did not see: `auto` then falls back
        refused = dep_refused(model_config, sm_version=107)
        if bounded_replay_on_generation(model_config):
            refused.append("bounded_replay_on_generation (the remote-tail replay)")
        if refused:
            raise NoTarget(
                f"the deepseek_v41 dep16 target does not implement: {'; '.join(refused)}"
            )
        require_peer_memory(model_config)
        model_config = text_model_config(model_config)
        cfg = model_config.pretrained_config
        # the inherited shell builds the DSpark draft and its worker (the draft stages are the checkpoint's `mtp.*`)
        super().__init__(
            ModelingV2Core(model_config),
            model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        opt_into_small_m_gemm(self)

    def forward(self, *args, return_context_logits: bool = False, **kwargs) -> torch.Tensor:
        """Tell the core (`all_token_states_required`) whether anything reads non-final rows: context logits or a
        DSpark gather's full-context demand; a bounded replay is refused for such a step."""
        required = bool(return_context_logits)
        spec_metadata = kwargs.get("spec_metadata")
        if (
            isinstance(spec_metadata, DSparkSpecMetadata)
            and spec_metadata.gather_ids is not None
            and spec_metadata._requires_all_context_logits is not None
        ):
            required = spec_metadata._requires_all_context_logits
        kwargs["all_token_states_required"] = required
        refuse_image_step(kwargs.get("multimodal_params"))
        return super().forward(*args, return_context_logits=return_context_logits, **kwargs)

    def validate_request(self, request) -> None:
        """Engine hook at admission: the target serves text only, so a context request with image input is refused."""
        refuse_image_request(request)

    def prepare_adp_inputs(
        self, attn_metadata, *, all_token_states_required: bool, requests=None
    ) -> None:
        """Engine hook, before the attention-DP count exchange: fix which rows of each context chunk run the decoder
        half, so the exchange carries the decoder row counts of every rank (the experts' collectives use them)."""
        attn_metadata.decoder_replay_plan = csa2_replay_plan(
            self.model, attn_metadata, all_token_states_required, requests
        )

    def release_request_state(self, request_id: int) -> None:
        """Engine hook (completion, cancellation, a warm-up dummy): the request's Engram look-back row is freed."""
        self.model.release_request_state(request_id)

    def prepare_request_inputs(
        self, scheduled_requests, attn_metadata, promoted_context_request_ids
    ) -> None:
        """Engine hook, called outside graph capture before the step's inputs are built."""
        # the previous step's forward reads what this writes: write on the forward's stream, in its order
        stream = self.model._fwd_stream
        with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
            self.model.on_step(scheduled_requests, attn_metadata.kv_cache_manager)

    def load_weights(self, weights, *args, **kwargs) -> None:
        self.model.load(weights)
        load_head(self, weights)

    def post_load_weights(self) -> None:
        super().post_load_weights()
        self.model.post_load()
        arm_dspark_draft(self)
        worker = getattr(self, "spec_worker", None)
        mapping = getattr(worker, "mapping", None)
        # Attention-DP ranks check their own verify rows (no all-gather): the check runs beside the worker's passes.
        if mapping is not None:
            worker.enable_nonfinite_flags_op(None, beside_passes=True)
