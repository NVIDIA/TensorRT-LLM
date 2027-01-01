# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash-NVFP4 on SM107 as TP16: two TP8 attention replicas over MoE TP4 x EP4.

The trunk (Hyper-Connection loop, routed and shared experts, Engram) and the registration shell; attention is in
`attention.py`. Text input only; speculative decoding only with the embedded DSpark draft.
"""

import contextlib
import dataclasses
import functools
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.host_staging import copy_host_to_device
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
    fp4_block_scale_moe_runner,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_decoder_replay import (
    csa2_complete_encoder_replay,
    csa2_encoder_recovery,
    csa2_encoder_replay_enabled,
    csa2_encoder_replay_tokens,
    csa2_replay_plan,
    csa2_replay_policy,
    csa2_step_replay_plan,
    csa2_uses_private_decoder_cache,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (
    SMALL_M_ROWS,
    csa2_mxfp8_gemm_prewarm,
    csa2_mxfp8_gemm_tune_rows,
    csa2_mxfp8_graph_rows,
    csa2_mxfp8_linear,
    mxfp8_row_scales,
    mxfp8_swizzled_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope import (
    csa2_rope_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_sparse_decode import (
    csa2_direct_decode_cluster16_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
    csa2_stock_rope_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.comm.engine_comm import (
    engine_allreduce,
    engine_allreduce_create,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.embedding.token_embedding import (
    token_embedding,
    token_embedding_create,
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
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.dsv4_route_nvfp4_quant import (
    dsv4_route_nvfp4_quant,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.dsv4_router_logits import (
    dsv4_router_logits,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.nvfp4_fp8_quantize import (
    MIN_ROWS as FP8_1X128_MIN_ROWS,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.nvfp4_fp8_quantize import (
    nvfp4_fp8_quantize,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_allreduce_post_collapse_norm import (
    hc_allreduce_post_collapse_norm,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_boundary import hc_boundary
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_coefficients import (
    hc_coefficients,
    hc_coefficients_fma,
    hc_fma_fits,
    hc_fma_state,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_lowm import (
    hc_lamport_workspace,
    hc_split_enabled,
    moe_unfinalized,
    moe_unfinalized_finalize,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_mega_boundary import (
    hc_mega_boundary,
    hc_mega_boundary_prewarm,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (
    hc_post_collapse_norm,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_mapping import (
    hc_post_mapping,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pre import hc_pre
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pre_mapping import (
    hc_pre_mapping,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.step_hooks import (
    DECODE_COPY_PLAN,
    decode_host_hooks,
    step_hooks,
)
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.models.modeling_utils import DecoderModel
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph.context import is_in_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.speculative.dspark import DSparkSpecMetadata
from tensorrt_llm._torch.utils import AuxStreamType, decode_stream_priority
from tensorrt_llm._utils import get_sm_version, maybe_pin_memory
from tensorrt_llm.logger import logger

from ..common import Fp8Rows, KvPools, opt_into_small_m_gemm, text_model_config
from ..engram_hash import ENGRAM_RING, EngramHash, engram_buckets
from ..image_input import refuse_image_request, refuse_image_step
from ..limits import checkpoint_dir, require_peer_memory, tep8_refused
from ..loaders import load_head
from ..ops.engram.engram_ll_allgather import (
    engram_ll_allgather,
    ll_allgather_takes,
    ll_allgather_workspace,
    nonfinite_flags_any_rank,
)
from ..ops.engram.engram_ll_allgather_pair import (
    ENGRAM_SIDE_MAX_PROGRAMS,
    engram_ll_allgather_pair,
    ll_allgather_pair_takes,
)
from ..ops.moe.dsv4_route_tables import (
    DYNAMIC_EP_SIZES,
    ROUTING_TABLE_TILES,
    _tables,
    dsv4_route_nvfp4_quant_tables,
    dsv4_route_tables,
    dynamic_ep_applies,
    fp4_moe_runner_tables,
    routing_table_max_ctas,
    routing_tables_fit,
    table_permutation,
)
from ..ops.moe.shared_expert_lowm import MAX_ROWS as SHARED_LOWM_MAX_ROWS
from ..shared_expert import K32SharedExpert
from ..swa_tables import engine_swa_tables
from . import weights as _weights
from .attention import (
    StepCtx,
    _Attention,
    join_owner_plan,
    positions_read_behind_plans,
    prefetch_step_plans,
)
from .ops.engram.engram_gate_collapse_norm import (
    engram_gate_collapse_norm,
    engram_gate_collapse_norm_takes,
)
from .ops.moe.lowm_moe_tables import MAX_ROWS as LOWM_MAX_ROWS
from .ops.moe.lowm_moe_tables import MIN_ROWS as LOWM_MIN_ROWS
from .ops.moe.lowm_moe_tables import TILE as LOWM_TILE
from .ops.moe.lowm_moe_tables import (
    dsv4_router_keys,
    lowm_fold_rows,
    lowm_lamport_buffer,
    lowm_moe_prime,
    lowm_moe_serves,
    nvfp4_lowm_moe_folded,
    nvfp4_lowm_moe_tables,
)
from .ops.moe.shared_expert_split import (
    SPLIT_ROWS,
    shared_expert_split,
    shared_split_fits,
    shared_split_prime,
    shared_split_ranges,
)
from .ops.residual.hc_allreduce_rsar import MAX_ROWS as RSAR_MAX_ROWS
from .ops.residual.hc_allreduce_rsar import (
    hc_allreduce_rsar,
    rsar_fc2_reserve_sms,
    rsar_fits,
    rsar_prime,
    rsar_takes,
)
from .ops.residual.hc_embed_collapse_norm import (
    hc_embed_collapse_norm,
    hc_embed_collapse_norm_capable,
    hc_embed_collapse_norm_takes,
)

_BLOCK = 32  # FP8 block edge of the checkpoint's dense weights
_HC_POST_MULT = 2.0  # post-mix scale of the Hyper-Connections (`post = 2 * sigmoid(.)`)
# Shared-memory carveout (%) of the one-launch mHC coefficients where the decode shared expert is split.
_SPLIT_FMA_SMEM_CARVEOUT = 0
# Loop index before which both Engram layers' WKV shards are projected.
_ENGRAM_PROJECT_AT = 0
# Loop index that issues the second Engram layer's lookup, gathers and projection (Engram stream).
_ENGRAM_SECOND_AT = 4
# Low-M weight boundary that takes a rank's whole Engram WKV shard in one launch.
_WKV_WHOLE_LOWM_BYTES = 20 << 20  # 20 MiB
_RING = ENGRAM_RING  # positions of history per slot
_MAX_REQS = 4096
# Uniform steps up to these rows and rows per request read their request rows and offsets from load-time tables.
_UNIFORM_ROWS, _UNIFORM_MAX_L = 4096, 16
# Rows of an eager generation step on the paged path; a CUDA-graph step takes it at any width.
_PAGED_MAX_ROWS = 4096


def _engram_side_gather_takes(gather, n: int, looked) -> bool:
    """Whether the step's lookup gather can run on the Engram stream (both layers' lookups and WKV shards in one pair
    each), so all of the group's gathers run there. Shapes only: every rank decides alike."""
    if len(looked) != 2:
        return False
    embs = [emb for _, _, emb in looked]
    wkv = [e.wkv_cols for _, e, _ in looked]
    return (
        embs[0].shape == embs[1].shape
        and ll_allgather_pair_takes(gather, n, embs[0].shape[1], embs[0].dtype)
        and wkv[0] == wkv[1]
        and ll_allgather_pair_takes(gather, n, wkv[0], torch.bfloat16)
    )


class _Engram(nn.Module):
    """Adds a gated n-gram lookup into the residual stream (layers 1 and 14)."""

    # The pinned host table is filled in place, which only the regular checkpoint load does.
    _requires_regular_checkpoint_loading = True

    # Engine hook: the decode-graph warmup tunes the DSpark drafter's MXFP8 projection to FlashInfer.
    _use_flashinfer_mxfp8_decode_graph_default = True

    def __init__(self, cfg, mapping, hash_index: int):
        super().__init__()
        self.mapping = mapping
        self.hash_index = hash_index
        self.hc = cfg.hc_mult
        self.dim = cfg.hidden_size
        self.head_dim = cfg.engram_head_dim
        self.cfg = cfg  # the quantization config picks the table format at load
        self.rows = cfg.engram_num_embeddings[hash_index]
        self.eps = cfg.rms_norm_eps
        self.cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads
        self.bucket_sizes = engram_buckets(cfg)[1][hash_index]
        self.table = None
        self.wkv = None
        self.wkv_q = self.wkv_cols = self.alpha = self.gate_w = None  # see `load`
        self.q_weight = nn.Parameter(torch.ones(self.hc, self.dim), requires_grad=False)
        self.k_weight = nn.Parameter(torch.ones(self.hc, self.dim), requires_grad=False)
        self.allreduce = engine_allreduce_create(mapping)
        self.events = (
            torch.cuda.Event(),
            torch.cuda.Event(),
        )  # (looked up, projected) of the precomputed path

    def load(self, weights, prefix: str, device, share_key: Optional[str]) -> None:
        emb = weights[prefix + "embed.weight"]
        sc = weights[prefix + "embed.scale"]
        mxfp4 = engram_table_mxfp4(self.cfg, prefix)
        self.table = ShardedFp8MultiHeadEmbedding(
            list_of_N=list(self.bucket_sizes),
            D=self.head_dim,
            block_size=_BLOCK,
            dtype=torch.bfloat16,
            tp_size=self.mapping.tp_size,
            tp_rank=self.mapping.tp_rank,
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
        w, s = weights[prefix + "wkv.weight"].to(device), weights[prefix + "wkv.scale"].to(device)
        if w.dtype != torch.float8_e4m3fn:
            # MV2-EXCEPTION(routing): the engram wkv's storage dtype is known only after the weights are read, so it is
            # declined at load; auto still falls back to V1
            raise NoTarget(
                f"the deepseek_v41 sm107_tep16 target does not implement: {prefix}wkv.weight in {w.dtype} (the engram "
                "wkv is E4M3 in the checkpoint)"
            )
        self.wkv = w.contiguous()
        self.wkv_s = mxfp8_row_scales(s, tuple(w.shape))
        self.wkv_sw = mxfp8_swizzled_scales(self.wkv_s)
        self.wkv_alpha = torch.ones(1, dtype=torch.float32, device=device)
        # This rank's `out / tp` WKV rows, which the decode path projects before gathering the shards.
        out_f, in_f = w.shape
        if out_f % self.mapping.tp_size == 0 and (out_f // self.mapping.tp_size) % 128 == 0:
            rows = out_f // self.mapping.tp_size
            r0 = self.mapping.tp_rank * rows
            ws = self.wkv_s[r0 : r0 + rows].contiguous()
            self.wkv_q = (
                w.view(torch.float8_e4m3fn)[r0 : r0 + rows].contiguous(),
                ws,
                mxfp8_swizzled_scales(ws),
            )
            self.wkv_cols = rows
            self.alpha = torch.ones(1, dtype=torch.float32, device=device)
        self.q_weight.data.copy_(weights[prefix + "q_weight"])
        self.k_weight.data.copy_(weights[prefix + "k_weight"])
        self.gate_w = (self.q_weight.float() * self.k_weight.float()).contiguous()

    def _lookup(self, ids: torch.Tensor) -> torch.Tensor:
        """ids [m, cols] bucket-local -> [m, cols, head_dim] bf16; what this rank's table shard does not hold is 0."""
        out = self.table(ids)
        if out.shape[1] == self.cols:
            return out
        full = out.new_zeros(ids.shape[0], self.cols, self.head_dim)
        full[:, self.table.head_start : self.table.head_start + out.shape[1]] = out
        return full

    # ---- decode sizes: lookup and projection ahead of the layer, peer-memory gathers
    def precomputes(self, n: int, gather) -> bool:
        """Whether a step of `n` rows takes the precomputed path (shapes only, so every rank decides alike)."""
        return (
            self.wkv_q is not None
            and self.table.shard_heads
            and ll_allgather_takes(
                gather, n, self.table.num_local_heads * self.head_dim, torch.bfloat16
            )
            and ll_allgather_takes(gather, n, self.wkv_cols, torch.bfloat16)
        )

    def lookup_async(
        self,
        ids: torch.Tensor,
        stream: torch.cuda.Stream,
        done: torch.cuda.Event,
        ordered: bool = False,
    ) -> torch.Tensor:
        """This rank's heads of the table rows `[n, local_heads * head_dim]`, looked up on `stream`, `done` recorded
        after. `ordered`: `ids` were produced on `stream`."""
        if not ordered:
            stream.wait_stream(torch.cuda.current_stream())
        ids.record_stream(stream)
        with torch.cuda.stream(stream):
            emb = self.table(ids, background=True).flatten(1)
            done.record()
        emb.record_stream(torch.cuda.current_stream())
        return emb

    def project_async(
        self,
        emb: torch.Tensor,
        stream: torch.cuda.Stream,
        done: torch.cuda.Event,
        after_current: bool = True,
    ) -> torch.Tensor:
        """This rank's WKV columns `[n, out / tp]` of the gathered lookup `emb`, projected on `stream` after the current
        stream's work (`done` recorded after); with `after_current=False`, `emb` was gathered on `stream` itself."""
        cur = torch.cuda.current_stream()
        if after_current:
            stream.wait_stream(cur)
        emb.record_stream(stream)
        with torch.cuda.stream(stream):
            kv = csa2_mxfp8_linear(
                emb, *self.wkv_q, self.alpha, lowm_max_weight_bytes=_WKV_WHOLE_LOWM_BYTES
            )
            done.record()
        kv.record_stream(cur)
        return kv

    def forward_precomputed(
        self, x: torch.Tensor, kv: tuple, gather, projected: torch.cuda.Event
    ) -> torch.Tensor:
        """x [n, hc, d] -> x + gate * value; `kv = (tensor, gathered)` is the whole WKV, or this rank's shard to
        gather here."""
        torch.cuda.current_stream().wait_event(projected)
        kv, gathered = kv
        if not gathered:
            kv = engram_ll_allgather(gather, kv)
        return engram_gate_fused(
            x.contiguous(), kv, self.q_weight, self.k_weight, self.gate_w, self.eps
        )

    def forward_precomputed_entry(
        self,
        x: torch.Tensor,
        kv: tuple,
        gather,
        projected: torch.cuda.Event,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> tuple:
        """`forward_precomputed` and the entry's collapse norm in one launch -> (residual, attention input)."""
        torch.cuda.current_stream().wait_event(projected)
        kv, gathered = kv
        if not gathered:
            kv = engram_ll_allgather(gather, kv)
        return engram_gate_collapse_norm(
            x.contiguous(), kv, self.gate_w, self.eps, pre_mix, norm_weight, norm_eps
        )

    def forward(self, x: torch.Tensor, ids: torch.Tensor, all_rank_num_tokens) -> torch.Tensor:
        """x [n, hc, d]; ids [n, cols] -> x + gate * value; the shards' partial lookups are summed over the group."""
        emb = engine_allreduce(self.allreduce, self._lookup(ids))
        kv = csa2_mxfp8_linear(emb.flatten(-2), self.wkv, self.wkv_s, self.wkv_sw, self.wkv_alpha)
        # the precomputed path's gate: the two-norm Triton gate reduces in another order
        return engram_gate_fused(
            x.contiguous(), kv, self.q_weight, self.k_weight, self.gate_w, self.eps
        )


_SF_VEC = 16
_MOE_MAX_T = 8192  # the runner's certified token column
# The runner's routing type (DeepSeekV3, n_group = topk_group = 1): the autotuner's dummy routing follows it.
_ROUTING_METHOD, _N_GROUP, _TOPK_GROUP = 2, 1, 1
_ACT_TYPE_SWIGLU = 0


def _moe_chunk_sizes(total: int) -> list:
    full, rest = divmod(total, _MOE_MAX_T)
    return [_MOE_MAX_T] * full + ([rest] if rest else [])


class _Moe(nn.Module):
    """Routed NVFP4 experts; returns this rank's partial sum. With `dynamic` every rank holds its MoE-TP shard of all
    the experts and a decode call on routing tables runs this EP rank's share of the experts it uses."""

    def __init__(self, cfg, mapping, dynamic: bool = False):
        super().__init__()
        self.cfg, self.topk = cfg, cfg.num_experts_per_tok
        self.tp, self.tp_rank = mapping.moe_tp_size, mapping.moe_tp_rank
        self.local = cfg.n_routed_experts // mapping.moe_ep_size
        self.offset = mapping.moe_ep_rank * self.local
        # (rank, N) of the dynamic split, None: the static window
        self.dynamic_rank = (mapping.moe_ep_rank, mapping.moe_ep_size) if dynamic else None
        # the experts whose weights this rank holds
        self.held_offset, self.held = (
            (0, cfg.n_routed_experts) if dynamic else (self.offset, self.local)
        )
        self.inter_t = _weights.padded_inter(cfg.moe_intermediate_size, self.tp)
        h, e, i = cfg.hidden_size, self.held, self.inter_t
        f8, u8, f32 = torch.float8_e4m3fn, torch.uint8, torch.float32

        def buf(*shape, dtype):
            return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

        self.gate_weight = buf(cfg.n_routed_experts, h, dtype=torch.bfloat16)
        self.gate_bias = buf(cfg.n_routed_experts, dtype=f32)
        self.fc1_w = buf(e, 2 * i, h // 2, dtype=u8)
        self.fc1_s = buf(e, 2 * i, h // _SF_VEC, dtype=f8)
        self.fc2_w = buf(e, h, i // 2, dtype=u8)
        self.fc2_s = buf(e, h, i // _SF_VEC, dtype=f8)
        self.o1, self.o1_gate, self.o2, self.clamp = (buf(e, dtype=f32) for _ in range(4))
        self.g1 = buf(1, dtype=f32)
        self._table_tile: dict = {}  # rows -> the routing-table tile the runner's tactic ran on
        # Unfinalized calls of `LOWM_MIN_ROWS` up to this many rows run the CuTe pair on tile-8 tables; 0: the runner.
        self.lowm_rows = (
            LOWM_MAX_ROWS if dynamic and lowm_moe_serves(get_sm_version(), h, i, e) else 0
        )
        # Unfinalized quantized calls of up to this many rows route inside the pair's FC1 (set in `post_load`).
        self.fold_rows = 0
        self.fold_flag: Optional[torch.Tensor] = None  # the layer's fold generations (int32 [2])
        # Lamport FC2 buffer that the MoE-finalize boundary polls (set in `_Layer.post_load`).
        self.lamport_fc2: Optional[torch.Tensor] = None

    def post_load(self) -> None:
        """Fix the folded rows and compile the CuTe pair's kernels now, on tables that assign no work."""
        if not self.lowm_rows:
            return
        dev = self.gate_bias.device
        lowm_moe_prime(
            self.fc1_w, self.fc1_s, self.clamp, self.fc2_w, self.fc2_s, self.o1, self.o1_gate, self.o2, self.topk,
        )  # fmt: skip
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        size = self.dynamic_rank[1]
        self.fold_rows = min(
            self.lowm_rows,
            lowm_fold_rows(sms, self.topk, self.cfg.n_routed_experts, self.inter_t, size),
        )
        self.fold_flag = torch.zeros(2, dtype=torch.int32, device=dev)
        if self.fold_rows:
            xq = torch.zeros((1, self.cfg.hidden_size // 2), dtype=torch.uint8, device=dev)
            xsf = torch.zeros((self.cfg.hidden_size // 16,), dtype=torch.uint8, device=dev)
            self._run_folded(
                torch.zeros((1, self.cfg.hidden_size), dtype=torch.bfloat16, device=dev),
                (xq, xsf),
                torch.zeros(2, dtype=torch.int32, device=dev),
            )
            torch.cuda.current_stream().synchronize()

    def lamport_step(self, n: int) -> bool:
        """Whether an unfinalized call of `n` rows writes its FC2 rows into `lamport_fc2`."""
        return (
            self.lamport_fc2 is not None
            and LOWM_MIN_ROWS <= n <= self.lowm_rows
            and routing_tables_fit(n, self.local, self.cfg.n_routed_experts)
        )

    def _fc2_out(self, n: int, lamport: bool) -> tuple:
        """The pair's `(lamport_out, fc2_reserve_sms)` for a call of `n` rows."""
        return (self.lamport_fc2, rsar_fc2_reserve_sms(n)) if lamport else (None, 0)

    def _run_folded(self, chunk: torch.Tensor, xq, flag: torch.Tensor, lamport: bool = False):
        """`_run_on_tables` with the routing folded into the CuTe pair's FC1, behind the router keys launch."""
        n, dev = chunk.shape[0], chunk.device
        if not chunk.is_contiguous() or chunk.data_ptr() % 32:
            chunk = chunk.clone(memory_format=torch.contiguous_format)
        _, scores, keys = dsv4_router_keys(chunk, self.gate_weight, self.gate_bias, flag[1:])
        experts = self.cfg.n_routed_experts
        ids = torch.empty((n, self.topk), dtype=torch.int32, device=dev)
        weights = torch.empty((n, self.topk), dtype=torch.bfloat16, device=dev)
        tables = _tables(n, self.topk, experts, experts, [LOWM_TILE], dev)
        rank, size = self.dynamic_rank
        xq, xsf = xq
        out = nvfp4_lowm_moe_folded(
            xq, xsf.reshape(-1).view(torch.float8_e4m3fn), self.fc1_w, self.fc1_s, self.clamp, self.fc2_w,
            self.fc2_s, self.o1, self.o1_gate, self.o2, self.topk, tables,
            routing_table_max_ctas(n, self.topk, experts, self.dynamic_rank), scores, keys, rank, size,
            float(self.cfg.routed_scaling_factor), ids, weights, flag, *self._fc2_out(n, lamport),
        )  # fmt: skip
        perm, _ = table_permutation(out, tables, [LOWM_TILE], n, self.topk)
        return [out[0], out[1], perm], weights

    def boundary_quantizes(self, n: int) -> bool:
        """Whether a step of `n` rows routes on the tables from rows the FFN boundary quantized."""
        return routing_tables_fit(n, self.local, self.cfg.n_routed_experts)

    def _window(self, t: torch.Tensor) -> torch.Tensor:
        """The static EP window's slice (a view) of a per-expert operand."""
        return (
            t
            if self.held == self.local
            else t.narrow(0, self.offset - self.held_offset, self.local)
        )

    def _run_on_tables(self, chunk: torch.Tensor, finalize: bool, xq=None, lamport: bool = False):
        """Decode sizes: the routing launch also writes the routing tables; unfinalized calls of
        `LOWM_MIN_ROWS`..`lowm_rows` rows run the CuTe pair (`lamport`: Lamport FC2 rows)."""
        n = chunk.shape[0]
        if not finalize and xq is not None and LOWM_MIN_ROWS <= n <= self.fold_rows:
            return self._run_folded(chunk, xq, self.fold_flag, lamport)
        lowm = not finalize and LOWM_MIN_ROWS <= n <= self.lowm_rows
        tile = self._table_tile.get(n)
        tiles = [LOWM_TILE] if lowm else (list(ROUTING_TABLE_TILES) if tile is None else [tile])
        logits = dsv4_router_logits(chunk, self.gate_weight)
        if xq is not None:  # the FFN boundary wrote the NVFP4 rows: the launch only routes
            topk_ids, topk_w, tables = dsv4_route_tables(
                logits,
                self.gate_bias,
                self.topk,
                self.cfg.routed_scaling_factor,
                chunk.shape[1],
                self.offset,
                self.local,
                tiles,
                self.dynamic_rank,
            )
            xq, xsf = xq
        else:
            topk_ids, topk_w, xq, xsf, tables = dsv4_route_nvfp4_quant_tables(
                logits,
                self.gate_bias,
                chunk,
                self.g1,
                self.topk,
                self.cfg.routed_scaling_factor,
                self.offset,
                self.local,
                tiles,
                self.dynamic_rank,
            )
        experts, dyn = self.cfg.n_routed_experts, self.dynamic_rank
        if lowm:
            out = nvfp4_lowm_moe_tables(
                xq, xsf.reshape(-1).view(torch.float8_e4m3fn), self.fc1_w, self.fc1_s, self.clamp, self.fc2_w,
                self.fc2_s, self.o1, self.o1_gate, self.o2, self.topk, tables,
                routing_table_max_ctas(n, self.topk, experts, dyn), *self._fc2_out(n, lamport),
            )  # fmt: skip
            perm, _ = table_permutation(out, tables, tiles, n, self.topk)
            return [out[0], out[1], perm], topk_w
        out = fp4_moe_runner_tables(
            xq, xsf.reshape(-1).view(torch.float8_e4m3fn), self.fc1_w, self.fc1_s, self.clamp, self.fc2_w, self.fc2_s,
            self.o1, self.o1_gate, self.o2, self.cfg.n_routed_experts, self.topk, self.inter_t, self.offset, self.local,
            _ROUTING_METHOD, finalize, _ACT_TYPE_SWIGLU, topk_w, topk_ids, tables, tiles,
            _N_GROUP, _TOPK_GROUP, self.cfg.routed_scaling_factor,
            cute_fc2=not finalize,  # FC1-only TRTLLM-Gen run plus the CuTe DSL FC2
            routing_max_ctas=routing_table_max_ctas(n, self.topk, experts, dyn),
            dynamic_experts=experts if dyn is not None else 0,
        )  # fmt: skip
        if finalize:
            return out, topk_w
        perm, used = table_permutation(out, tables, tiles, n, self.topk)
        # MV2-EXCEPTION(modelcore): the tile the runner's tactic takes is known only after a run reports it, so eager
        # steps record it. MV2-EXCEPTION(target): a capture replays the tile its warm-up runs settled on.
        if not torch.cuda.is_current_stream_capturing():
            if used is None:
                self._table_tile.pop(n, None)
            else:
                self._table_tile[n] = used
        return [out[0], out[1], perm], topk_w

    def _run(self, chunk: torch.Tensor, finalize: bool, xq=None, lamport: bool = False):
        if routing_tables_fit(chunk.shape[0], self.local, self.cfg.n_routed_experts):
            return self._run_on_tables(chunk, finalize, xq, lamport)
        # Routing and the NVFP4 quantization of the rows in one launch (row-major scales).
        logits = dsv4_router_logits(chunk, self.gate_weight)
        topk_ids, topk_w, xq, xsf = dsv4_route_nvfp4_quant(
            logits, self.gate_bias, chunk, self.g1, self.topk, self.cfg.routed_scaling_factor
        )
        w = self._window
        out = fp4_block_scale_moe_runner(
            None, None, xq, xsf.reshape(-1).view(torch.float8_e4m3fn),
            w(self.fc1_w), w(self.fc1_s), None, None, None, w(self.clamp),
            w(self.fc2_w), w(self.fc2_s), None,
            w(self.o1), w(self.o1_gate), w(self.o2),
            self.cfg.n_routed_experts, self.topk, _N_GROUP, _TOPK_GROUP,
            self.inter_t, self.offset, self.local, self.cfg.routed_scaling_factor,
            _ROUTING_METHOD, finalize, _ACT_TYPE_SWIGLU, topk_w, topk_ids,
        )  # fmt: skip
        return out, topk_w

    def _experts(self, x: torch.Tensor) -> torch.Tensor:
        chunks = torch.split(x, _moe_chunk_sizes(x.shape[0]), dim=0)
        parts = [self._run(chunk, True)[0][0] for chunk in chunks]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def experts_unfinalized(self, x: torch.Tensor, xq=None, lamport: bool = False):
        """-> (expert rows `[P, h]`, routing weights `[n, topk]`, row per (token, slot) or -1) for the next boundary
        to combine and all-reduce; one chunk only. `lamport`: Lamport FC2 rows."""
        assert x.shape[0] <= _MOE_MAX_T
        out, topk_w = self._run(x, False, xq, lamport=lamport)
        return out[0], topk_w, out[2]

    def forward(self, x: torch.Tensor, all_rank_num_tokens) -> torch.Tensor:
        return self._experts(x.contiguous())  # this rank's partial sum


@dataclass
class _HcState:
    """The residual stream between layers. A deferred state (`post` set) leaves the last FFN's post update, and the
    all-reduce of its partial sum `x_prev`, to the next boundary."""

    residual: torch.Tensor  # [n, hc, d] bf16
    pre_mix: torch.Tensor  # [n, hc] fp32
    post: Optional[torch.Tensor] = None  # [n, hc] fp32
    comb: Optional[torch.Tensor] = None  # [n, hc, hc] fp32
    x_prev: Optional[torch.Tensor] = None  # [n, d] bf16 or MoeUnfinalized
    allreduce: Optional[Callable] = None  # set while x_prev is still a partial sum
    coeff_event: Optional[torch.cuda.Event] = None
    # (residual, normalized input) of the next layer's attention entry, where a launch ahead computed them
    entry: Optional[tuple] = None

    @property
    def deferred(self) -> bool:
        return self.post is not None

    def wait_coefficients(self) -> None:
        if self.coeff_event is not None:
            torch.cuda.current_stream().wait_event(self.coeff_event)
            self.coeff_event = None

    def reduced_x_prev(self) -> torch.Tensor:
        if self.allreduce is not None:
            self.x_prev = self.allreduce(self.x_prev)
            self.allreduce = None
        return self.x_prev


class _Layer(nn.Module):
    def __init__(
        self, model_config: ModelConfig, layer_idx: int, aux_stream_dict, engram_slot, attn_mapping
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
        self.topk = cfg.num_experts_per_tok

        self.attn = _Attention(cfg, layer_idx, attn_mapping)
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
            )  # `hc_boundary.prepare_weight(fn)`, built by `post_load`
        spec = getattr(model_config, "spec_config", None)
        self.moe = _Moe(
            cfg,
            self.mapping,
            dynamic_ep_applies(
                getattr(model_config, "max_batch_size", None),
                spec.tokens_per_gen_step if spec is not None else 1,
                False,  # attention TP
                self.mapping.moe_ep_size,
                self.mapping.moe_tp_size,
                sizes=DYNAMIC_EP_SIZES,
            ),
        )
        self.tp = attn_mapping.tp_size
        self.count_shared = attn_mapping.pp_rank == 0
        self.shared = K32SharedExpert(
            self.dim, cfg.moe_intermediate_size, cfg.swiglu_limit, self.tp
        )
        # Outside the split, the replica that does not count the shared expert adds these zeros (set in `post_load`).
        self._zero_shared: Optional[torch.Tensor] = None
        # (start, width) of this replica's decode-piece columns at `SPLIT_ROWS`; None: no split
        self._shared_range: Optional[tuple] = None
        # Engram split steps fuse the gate with the entry's collapse norm (set in `post_load`)
        self._engram_entry = False
        self.engram = _Engram(cfg, attn_mapping, engram_slot) if engram_slot is not None else None
        self.attn.side_stream = (aux_stream_dict or {}).get(AuxStreamType.Attention)
        self.attn.weights_stream = (aux_stream_dict or {}).get("csa2_index_weights")
        self.lamport = None
        self.attn_lamport = None
        # Whether the split FFN-entry boundary takes the attention's O-B projection (set in `post_load`)
        self.o_b_in_boundary = False
        self._coeff_stream = (aux_stream_dict or {}).get(AuxStreamType.MhcCoefficients)
        self._fma = None  # {"attn" | "ffn": (weight, ticket)} of the one-launch coefficients, built by `post_load`
        self._fma_carveout: Optional[int] = None  # their carveout (None: the default)
        self._events = {
            k: (torch.cuda.Event(), torch.cuda.Event()) for k in ("attn", "ffn", "shared")
        }
        self._shared_stream = (aux_stream_dict or {}).get(AuxStreamType.MoeShared)
        # Fill target that ends the shared side stream where its last GEMM cannot release at exit
        self._se_fence: Optional[torch.Tensor] = None
        self.allreduce = engine_allreduce_create(
            self.mapping, model_config.allreduce_strategy, torch.bfloat16
        )
        self.attn_allreduce = engine_allreduce_create(
            attn_mapping, model_config.allreduce_strategy, torch.bfloat16
        )

    def post_load(
        self,
        lamport,
        attn_lamport,
        lamport_fc2: Optional[torch.Tensor] = None,
        dd_cluster16: bool = False,
    ) -> None:
        """`lamport_fc2`: the model's Lamport FC2 buffer, or None; `dd_cluster16`: every rank of the group places the
        direct decode's 16-CTA clusters up to the same rows."""
        if not self.count_shared:
            self._zero_shared = torch.zeros(
                SHARED_LOWM_MAX_ROWS,
                self.dim,
                dtype=torch.bfloat16,
                device=self.moe.gate_bias.device,
            )
        self._shared_range = None
        if self.shared.piece is not None:
            ranges = shared_split_ranges(self.shared.w2.shape[1] // self.shared.replicas)
            if all(
                shared_split_fits(rows, self.dim, width, self.shared.limit)
                for rows in SPLIT_ROWS
                for _, width in ranges
            ):
                self._shared_range = ranges[0] if self.count_shared else ranges[1]
                for rows in SPLIT_ROWS:
                    shared_split_prime(
                        self.moe.gate_bias.device, rows, self._shared_range[1], self.shared.limit
                    )
        self._engram_entry = bool(
            self.engram is not None and engram_gate_collapse_norm_takes(1, self.hc, self.dim)
        )
        if self._engram_entry:
            engram_gate_collapse_norm.prepare(self.moe.gate_bias.device)
        self.moe.post_load()
        self.attn.post_load(dd_cluster16)
        if hc_boundary.supported(self.dim):
            self.hc_attn_bw = hc_boundary.prepare_weight(self.hc_attn_fn, fp32=True)
            self.hc_ffn_bw = hc_boundary.prepare_weight(self.hc_ffn_fn, fp32=True)
            torch.cuda.current_stream().synchronize()
        self.lamport = lamport
        self.attn_lamport = attn_lamport
        self.o_b_in_boundary = attn_lamport is not None
        # MoE-finalize boundaries of up to this many rows run the rsar kernel; 0: the family op's kernel.
        self.rsar_rows = RSAR_MAX_ROWS if rsar_fits(lamport, self.dim, self.moe.topk) else 0
        if self.rsar_rows:
            for bf16_weights in (True, False):
                rsar_prime(lamport, self.moe.topk, bf16_weights)
        # Lamport FC2 rows only where rsar takes every row count the CuTe pair writes
        if lamport_fc2 is not None and self.rsar_rows >= self.moe.lowm_rows > 0:
            self.moe.lamport_fc2 = lamport_fc2
            self._se_fence = torch.zeros(1, dtype=torch.int32, device=lamport_fc2.device)
            rsar_prime(lamport, self.moe.topk, True, fc2_lamport=True)
        # The single-launch coefficients' FP32 mixer weight and arrival ticket per boundary.
        self._fma = None
        self._fma_carveout = None if self._shared_range is None else _SPLIT_FMA_SMEM_CARVEOUT
        if hc_fma_fits(1, self.dim, self.hc):
            self._fma = {
                n: hc_fma_state(
                    getattr(self, f"hc_{n}_fn"),
                    self.dim,
                    self.sinkhorn,
                    tf32_weight=False,
                    smem_carveout=self._fma_carveout,
                )
                for n in ("attn", "ffn")
            }
            torch.cuda.current_stream().synchronize()

    def _reduce(self, x: torch.Tensor):
        return engine_allreduce(self.allreduce, x)

    def _reduce_unfinalized(self, parts) -> torch.Tensor:
        return self._reduce(moe_unfinalized_finalize(parts))

    def _shared_expert(
        self, x: torch.Tensor, fp8, split: bool, release_at_exit: bool = False
    ) -> torch.Tensor:
        """This rank's shared-expert partial (with `split` this replica's columns of the decode piece);
        `release_at_exit`: the last launch releases its dependents only at its exit."""
        if split:
            return shared_expert_split(
                x, *self.shared.piece, self.shared.limit, *self._shared_range, release_at_exit
            )
        if release_at_exit:
            return self.shared(x, fp8, release_at_exit=True)
        return self.shared(x, fp8)

    def _shared_overlapped(self, x: torch.Tensor, fence: bool = False, split: bool = False):
        """-> (shared expert output, event to wait on or None); multi-stream steps run it on the side stream, whose last
        launch releases dependents only at completion with `fence`."""
        fp8 = None
        # MV2-EXCEPTION(target): graph-captured vs eager is this step's input: a capture takes the FP8 copy only once
        # its kernel is compiled, and only multi-stream (graph) steps overlap the shared expert.
        if (
            x.shape[0] >= FP8_1X128_MIN_ROWS
            and x.shape[1] % 512 == 0
            and nvfp4_fp8_quantize.ready(x.shape[1])
        ):
            fp8 = nvfp4_fp8_quantize(x.contiguous(), self.moe.g1)[2:]
        if self._shared_stream is None or not do_multi_stream():
            return self._shared_expert(x, fp8, split), None
        fork, done = self._events["shared"]
        fork.record()
        if fp8 is not None:
            for t in fp8:
                t.record_stream(self._shared_stream)
        at_exit = fence and (split or self.shared.piece_serves(x, fp8))
        with torch.cuda.stream(self._shared_stream):
            fork.wait()
            out = self._shared_expert(x, fp8, split, release_at_exit=at_exit)
            # a launch with no early release, so the next one starts once the shared expert has completed
            if fence and not at_exit:
                self._se_fence.zero_()
            done.record()
        return out, done

    def _ffn(self, x: torch.Tensor, all_rank_num_tokens, unfinalized: bool, xq=None):
        """This rank's partial of the routed and shared experts, reduced by the next boundary; `unfinalized`: the routed
        rows uncombined."""
        n = x.shape[0]
        # At the split's row counts each replica runs its part of the decode piece and both parts enter the sum.
        split = self._shared_range is not None and x.shape[0] in SPLIT_ROWS
        # Otherwise the replica that does not count the shared expert adds zeros.
        skip_shared = not split and not self.count_shared
        lamport = unfinalized and self.moe.lamport_step(n)
        if skip_shared:
            zeros = self._zero_shared
            shared = zeros[:n] if n <= zeros.shape[0] else zeros.new_zeros(n, zeros.shape[1])
            done = None
        else:
            shared, done = self._shared_overlapped(x, fence=lamport, split=split)
        if unfinalized:
            fc2, scales, perm = self.moe.experts_unfinalized(x, xq, lamport)
            routed = None
        else:
            routed = self.moe(x, all_rank_num_tokens)
        if done is not None:
            torch.cuda.current_stream().wait_event(done)
        if unfinalized:
            return moe_unfinalized(shared, fc2, scales.view(n, -1), perm.view(n, -1), lamport)
        return torch.add(routed, shared)

    def _engram_entry_fused(self, n: int) -> bool:
        """Whether this Engram layer's split step of `n` rows runs its gate and the entry's collapse norm in one
        launch."""
        return self._engram_entry and engram_gate_collapse_norm_takes(n, self.hc, self.dim)

    def _split(self, n: int) -> bool:
        """Whether a step of `n` rows splits its boundaries: the critical half in one launch, the coefficients on the
        side stream."""
        # MV2-EXCEPTION(target): graph-captured vs eager is this step's input: only multi-stream (graph) steps split.
        return (
            self._coeff_stream is not None
            and do_multi_stream()
            and hc_split_enabled(n, self.dim, self.hc)
        )

    def _coefficients(self, which: str, residual: torch.Tensor, release_after_wait: bool = False):
        """The boundary's own (pre, post, comb) on the side stream -> (pre, post, comb, event to wait on);
        `release_after_wait`: dependents can launch after the dependency wait."""
        scale, base = getattr(self, f"hc_{which}_scale"), getattr(self, f"hc_{which}_base")
        tail = (self.hc, self.sinkhorn, self.norm_eps, self.hc_eps, _HC_POST_MULT)
        fma = self._fma is not None and hc_fma_fits(residual.shape[0], self.dim, self.hc)
        fork, done = self._events[which]
        fork.record()
        with torch.cuda.stream(self._coeff_stream):
            fork.wait()
            if fma:
                weight, counter = self._fma[which]
                pre, post, comb = hc_coefficients_fma(
                    residual,
                    weight,
                    counter,
                    scale,
                    base,
                    *tail,
                    release_after_wait=release_after_wait,
                    smem_carveout=self._fma_carveout,
                    tf32_weight=False,
                )
            else:
                fn = getattr(self, f"hc_{which}_fn")
                pre, post, comb = hc_coefficients(residual, fn, scale, base, *tail)
            done.record()
        return pre, post, comb, done

    def _boundary(self, which, x_prev, residual, post_prev, comb_prev, pre_mix, mxfp8=None):
        """One lagged boundary of the attention or FFN sub-layer -> (residual, pre, post, comb, normalized input[, its
        MXFP8 copy or None where `mxfp8` is given], the event `comb` is pending on or None)."""
        norm = self.attn_norm if which == "attn" else self.ffn_norm
        fn, bw = getattr(self, f"hc_{which}_fn"), getattr(self, f"hc_{which}_bw")
        scale, base = getattr(self, f"hc_{which}_scale"), getattr(self, f"hc_{which}_base")
        n = residual.shape[0]
        args = (self.hc, self.sinkhorn, self.norm_eps, self.norm_eps, self.hc_eps, _HC_POST_MULT)
        with_post, mx = x_prev is not None, bool(mxfp8)
        # MV2-EXCEPTION(target): graph-captured vs eager is this step's input: multi-stream (graph) steps defer Sinkhorn
        # to the coefficient stream, and a capture runs a boundary kernel only in a variant already compiled.
        defer = (
            bw is not None
            and self._coeff_stream is not None
            and do_multi_stream()
            and hc_boundary.available(
                n, self.dim, with_post, self.sinkhorn, deferred=True, mxfp8=mx, fp32=True
            )
        )
        if with_post and hc_mega_boundary.available(n, self.dim):
            # 1024+ rows: DeepGEMM's one-launch boundary, which also writes the q_a | kv GEMM's MXFP8 input.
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
        if bw is not None and (
            defer
            or hc_boundary.available(n, self.dim, with_post, self.sinkhorn, mxfp8=mx, fp32=True)
        ):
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

    def _finalize_boundary(self, x_prev, residual, post_prev, comb_prev, pre_mix, norm):
        """The MoE-finalize boundary over the routed experts' group: the rsar kernel up to `rsar_rows` rows, else the
        family op."""
        if rsar_takes(x_prev, residual.shape[0], self.rsar_rows):
            return hc_allreduce_rsar(
                x_prev, residual, post_prev, comb_prev, pre_mix, norm, self.norm_eps, self.lamport
            )
        return hc_allreduce_post_collapse_norm(
            x_prev, residual, post_prev, comb_prev, pre_mix, norm, self.norm_eps, self.lamport
        )

    def _split_boundary(
        self, which, x_prev, partial, residual, post_prev, comb_prev, pre_mix, nvfp4_scale=None
    ):
        """Critical half of a split boundary -> (residual, normalized input[, its NVFP4 copy or None with
        `nvfp4_scale`]); `partial`: `x_prev` still has to be summed over the group."""
        norm = self.attn_norm if which == "attn" else self.ffn_norm
        if x_prev is None:
            return hc_post_collapse_norm(None, residual, None, None, pre_mix, norm, self.norm_eps)
        workspace = self.lamport if which == "attn" else self.attn_lamport
        if partial and workspace is not None and which == "attn" and nvfp4_scale is None:
            return self._finalize_boundary(x_prev, residual, post_prev, comb_prev, pre_mix, norm)
        if partial and workspace is not None:
            return hc_allreduce_post_collapse_norm(
                x_prev,
                residual,
                post_prev,
                comb_prev,
                pre_mix,
                norm,
                self.norm_eps,
                workspace,
                nvfp4_scale=nvfp4_scale,
            )
        out = hc_post_collapse_norm(
            x_prev, residual, post_prev, comb_prev, pre_mix, norm, self.norm_eps
        )
        return out if nvfp4_scale is None else (*out, None)

    def fused_close(self, st: _HcState, norm_weight: torch.Tensor) -> Optional[torch.Tensor]:
        """The stream close (last all-reduce, post update, collapse and norm) in one launch, or None where the split
        boundary does not apply."""
        if not (
            st.deferred
            and st.allreduce is not None
            and self.lamport is not None
            and self._split(st.residual.shape[0])
        ):
            return None
        st.wait_coefficients()
        return self._finalize_boundary(
            st.x_prev, st.residual, st.post, st.comb, st.pre_mix, norm_weight
        )[1]

    def publish_global(self, residual: torch.Tensor, pre_mix: torch.Tensor, ctx) -> None:
        """Bounded-replay boundary: publish the compressed KV and index-key rows of every row of the step before the
        rows are narrowed to the final window."""
        h = self._boundary("attn", None, residual, None, None, pre_mix)[4]
        self.attn.publish_global(h, ctx)

    def forward(
        self,
        st: _HcState,
        ctx,
        attn_metadata,
        engram: "_EngramStep",
        spec_metadata=None,
        capture_rows=None,
    ) -> _HcState:
        """`st` -> the state after this layer; `capture_rows`: the step rows of a bounded replay's decoder half, where
        the draft's captures go."""
        st.wait_coefficients()
        residual, pre_mix = st.residual, st.pre_mix
        split = self._split(residual.shape[0])
        lamport = self.lamport if split else None
        unfinalized = lamport is not None
        # the attention entry's (residual, normalized input) where the prologue or the Engram gate computes them
        entry = st.entry
        deferred = st.deferred
        if self.engram is not None:
            if deferred:  # the engram reads and rewrites the materialized stream
                if lamport is not None and st.allreduce is not None:
                    # all-reduce + post update in one launch
                    residual = self._finalize_boundary(
                        st.x_prev, residual, st.post, st.comb, pre_mix, self.attn_norm
                    )[0]
                else:
                    residual = hc_post_mapping(st.reduced_x_prev(), residual, st.post, st.comb)
                deferred = False
            kv_shard = engram.kv.get(self.layer_idx)
            if kv_shard is not None and split and self._engram_entry_fused(residual.shape[0]):
                # gate and collapse norm in one launch; the stream is materialized, so the entry has no post update
                entry = self.engram.forward_precomputed_entry(
                    residual, kv_shard, engram.gather, self.engram.events[1], pre_mix, self.attn_norm,
                    self.norm_eps,
                )  # fmt: skip
            elif kv_shard is not None:  # looked up and projected ahead of this layer
                residual = self.engram.forward_precomputed(
                    residual, kv_shard, engram.gather, self.engram.events[1]
                )
            else:
                residual = self.engram(
                    residual,
                    engram.ids[:, self.engram.hash_index],
                    attn_metadata.all_rank_num_tokens,
                )
        a_event = None
        if split:
            if entry is not None:
                residual, h = entry
            else:
                partial = deferred and st.allreduce is not None
                x_prev = (
                    (st.x_prev if partial and lamport is not None else st.reduced_x_prev())
                    if deferred
                    else None
                )
                residual, h = self._split_boundary(
                    "attn", x_prev, partial, residual, st.post, st.comb, pre_mix
                )
            # The split FFN boundary reads these after its dependency wait, which their launch releases.
            a_pre, a_post, a_comb, a_event = self._coefficients(
                "attn", residual, release_after_wait=True
            )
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
            # The draft reads the residual stream entering its target layers, captured beside the attention.
            on_side = getattr(spec_metadata, "capture_on_side_stream", None)
            rows = {} if capture_rows is None else {"row_indices": capture_rows}
            if on_side is not None:
                capture_done = on_side(self.layer_idx, residual.flatten(1), **rows)
            else:
                spec_metadata.maybe_capture_hidden_states(
                    self.layer_idx, residual.flatten(1), **rows
                )
        # this rank's partial sum, or the O-A latent the FFN-entry boundary projects
        x_attn = self.attn(h, ctx, None if split else h_mx, split and self.o_b_in_boundary)
        if capture_done is not None:
            torch.cuda.current_stream().wait_event(capture_done)
        f_event = None
        if split:
            torch.cuda.current_stream().wait_event(a_event)
            if self.attn_lamport is None:
                x_attn = engine_allreduce(self.attn_allreduce, x_attn)
            # the routed experts' NVFP4 rows come from the boundary's launch where the routing then only routes
            scale = (
                self.moe.g1
                if unfinalized and self.moe.boundary_quantizes(residual.shape[0])
                else None
            )
            residual, h, *xq = self._split_boundary(
                "ffn", x_attn, self.attn_lamport is not None, residual, a_post, a_comb, a_pre, scale
            )
            xq = xq[0] if xq else None
            f_pre, f_post, f_comb, f_event = self._coefficients("ffn", residual)
        else:
            x_attn = engine_allreduce(self.attn_allreduce, x_attn)
            if (
                a_event is not None
            ):  # the attention boundary's comb finishes on the coefficient stream
                torch.cuda.current_stream().wait_event(a_event)
            residual, f_pre, f_post, f_comb, h, f_event = self._boundary(
                "ffn", x_attn, residual, a_post, a_comb, a_pre
            )
        x = self._ffn(h, attn_metadata.all_rank_num_tokens, unfinalized, xq if split else None)
        # Leave the partial sum and the post update to the next boundary (or the stream close).
        return _HcState(
            residual, f_pre, f_post, f_comb, x,
            self._reduce_unfinalized if unfinalized else self._reduce,
            f_event,
        )  # fmt: skip


def _step_positions(attn_metadata, position_ids, n: int) -> torch.Tensor:
    """The step's token positions `[n]` int32: a generation step reads the CSA2 metadata's live positions, which the
    engine refreshes on the device; other steps read `position_ids`."""
    live = getattr(attn_metadata, "csa2_positions", None)
    if isinstance(live, torch.Tensor) and getattr(attn_metadata, "num_contexts", 1) == 0:
        assert live.dtype == torch.int32 and live.numel() >= n, (
            "the CSA2 metadata's positions cover the step's rows"
        )
        return live[:n]
    return position_ids.reshape(-1).to(torch.int32).contiguous()


class ModelingV2Core(DecoderModel):
    # The context path (`PrefillTarget`) runs eagerly: no whole-body prefill CUDA graph.
    supports_prefill_cuda_graph = False
    # The decode prologue's mark (`mark_prologue_start`): none until the engine marks a captured decode step.
    _prologue_pending = False
    _prologue_start: Optional[torch.cuda.Event] = None
    _prologue_event: Optional[torch.cuda.Event] = None
    # Layer 0's split attention entry comes from the token ids in one launch (set in `post_load`)
    _embed_entry = False

    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        # CUDA-graph step rows: MXFP8 GEMM tactics tuned at warm-up
        csa2_mxfp8_gemm_tune_rows(csa2_mxfp8_graph_rows(model_config))
        cfg = model_config.pretrained_config
        self.cfg = cfg
        self.mapping = model_config.mapping
        # two TP8 attention replicas over MoE TP4 x EP4
        self.attn_mapping = self.mapping.split_tp_replicas(2, moe_tp_size=4, moe_ep_size=2)
        self.hc = cfg.hc_mult
        self.norm_eps = cfg.rms_norm_eps
        # the Engram tokenizer and the node-shared table key read the checkpoint directory
        self.checkpoint_dir = checkpoint_dir(model_config)
        self.aux_stream_dict = {k: torch.cuda.Stream() for k in AuxStreamType}
        # The shared expert's stream runs at the decode graphs' priority: the next boundary waits for its output.
        self.aux_stream_dict[AuxStreamType.MoeShared] = torch.cuda.Stream(
            priority=decode_stream_priority(model_config.max_num_tokens)
        )
        self.aux_stream_dict["csa2_index_weights"] = (
            torch.cuda.Stream()
        )  # the second CSA2 side stream
        self.embed_tokens = token_embedding_create(
            cfg.vocab_size, cfg.hidden_size, torch.bfloat16, masked_kernel=True
        )
        slots = {lid: i for i, lid in enumerate(cfg.engram_layer_ids)}
        self.layers = nn.ModuleList(
            [
                _Layer(model_config, i, self.aux_stream_dict, slots.get(i), self.attn_mapping)
                for i in range(cfg.num_hidden_layers)
            ]
        )
        self.norm = nn.Parameter(
            torch.ones(cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.engram_hash: Optional[EngramHash] = None
        # Engram look-back rows; a request keeps its row until the engine releases it (`release_request_state`).
        self.engram_slots: Optional[EngramHistorySlots] = None
        self._prev_reqs = 0
        self._prev_ids = None  # the request ids `on_step` last placed in `req_slot`, in row order
        self._recovery = None  # this step's Encoder recovery `(hist_end, floor)` per request
        self._recovery_logged = False
        self._staging = {}  # pinned host staging of `on_step`'s uploads
        self._fwd_stream: Optional[torch.cuda.Stream] = None  # the stream the forward runs on
        self._step_inputs = (
            torch.cuda.Event()
        )  # the step's inputs are ready: the Engram stream forks here
        # multi-stream steps issue the second Engram layer at `_ENGRAM_SECOND_AT` and mark it here
        self._engram_second = torch.cuda.Event()
        self.ll_gather = None  # see `post_load`
        # A captured decode step's hash, Engram lookups and embedding start at its mark (`mark_prologue_start`).
        self._prologue_stream = torch.cuda.Stream(
            priority=decode_stream_priority(model_config.max_num_tokens)
        )
        # A generation step's window and owner plans run on this stream (`attention.prefetch_step_plans`).
        self._plans_stream = torch.cuda.Stream(
            priority=decode_stream_priority(model_config.max_num_tokens)
        )
        # A captured decode step refreshes its positions on the plans stream and its spans on this one
        self._spans_stream = torch.cuda.Stream(
            priority=decode_stream_priority(model_config.max_num_tokens)
        )
        self._spans_ready = torch.cuda.Event()
        self._prologue_event = torch.cuda.Event()
        self._prologue_done = torch.cuda.Event()
        self._prologue_pending = False
        self._prologue_start: Optional[torch.cuda.Event] = None
        self._pre_mix0: Optional[torch.Tensor] = None  # layer 0's `pre_mix` [_UNIFORM_ROWS, hc]
        # {rows per request L: (request row, (offset in the request, offset - L))} of up to `_UNIFORM_ROWS` rows
        self._uniform_rows = None
        self._prefill = PrefillTarget()
        self._decode = DecodeTarget()
        # Bounded decoder replay; the executor reads these names.
        self.decoder_replay_split, self.decoder_replay_window = csa2_replay_policy(
            cfg, model_config, captures=True
        )
        self.ced_kv_precompute = self.decoder_replay_split is not None
        self.encoder_replay_enabled = csa2_encoder_replay_enabled(
            model_config.max_num_tokens, self.decoder_replay_window, self.ced_kv_precompute
        )

    # ---- weights: see weights.py ---------------------------------------------------
    def load(self, weights: dict) -> None:
        _weights.load(self, weights)

    def post_load(self) -> None:
        # The groups' one-shot all-reduce workspaces and the Engram peer-memory all-gather (collective).
        lamport = hc_lamport_workspace(self.mapping, self.model_config.allreduce_strategy)
        self.ll_gather = ll_allgather_workspace(self.attn_mapping)
        attn_lamport = hc_lamport_workspace(self.attn_mapping, self.model_config.allreduce_strategy)
        from tensorrt_llm._torch.distributed.communicator import Distributed

        # Both replicas must enter the next MoE collective or decline the target together.
        ready = attn_lamport is not None and self.ll_gather is not None
        ready = all(Distributed.get(self.mapping).tp_allgather(ready, small_payload=True))
        # 16-CTA clusters only if every rank places them up to the same rows, so both replicas compute the same bits
        rows = csa2_direct_decode_cluster16_rows(self.layers[0].attn.wq_a.device)
        caps = Distributed.get(self.mapping).tp_allgather(rows, small_payload=True)
        dd_cluster16 = min(caps) > 0 and max(caps) == min(caps)
        if not ready:
            # MV2-EXCEPTION(routing): whether the group has peer memory is known only when it sets its buffers up
            # collectively, here at load; auto still falls back to V1
            raise NoTarget(
                "at least one attention group has no peer memory "
                f"(attention Lamport workspace {'missing' if attn_lamport is None else 'set up'}, Engram all-gather "
                f"{'missing' if self.ll_gather is None else 'set up'}; the split boundaries and the Engram gathers run "
                "on IPC or MNNVL peer memory)"
            )
        moe = self.layers[0].moe
        dim = self.layers[0].dim
        # One Lamport FC2 buffer for all layers (they run one at a time)
        lamport_fc2 = (
            lowm_lamport_buffer(moe.topk, moe.held, dim, moe.gate_bias.device)
            if moe.lowm_rows and rsar_fits(lamport, dim, moe.topk)
            else None
        )
        for layer in self.layers:
            layer.post_load(lamport, attn_lamport, lamport_fc2, dd_cluster16)
            if layer.engram is not None:
                layer.engram.table.post_load_weights()  # an importer of a node-shared table waits for its owner
        logger.info(
            f"modeling_v2 deepseek_v41 tep16 decode experts: rank {self.mapping.rank}, "
            + (
                f"dynamic EP {moe.dynamic_rank[0]} of {moe.dynamic_rank[1]}"
                if moe.dynamic_rank is not None
                else f"static window [{moe.offset}, {moe.offset + moe.local})"
            )
            + f", SM107 CuTe pair rows {LOWM_MIN_ROWS}..{moe.lowm_rows}" * bool(moe.lowm_rows)
            + f", routing fold rows {LOWM_MIN_ROWS}..{moe.fold_rows}" * bool(moe.fold_rows)
            + f", MoE-finalize boundary rsar rows 1..{self.layers[0].rsar_rows}"
            * bool(self.layers[0].rsar_rows)
            + ", FC2 rows polled in the Lamport FC2 buffer" * (moe.lamport_fc2 is not None)
            + (
                f", attention O-B in the FFN-entry boundary ({self.layers[0].attn_lamport.nranks} ranks)"
                if self.layers[0].o_b_in_boundary
                else ""
            )
            + ", direct decode on 16-CTA clusters" * dd_cluster16
            + ", mHC coefficients of 1..8 rows in one launch" * (self.layers[0]._fma is not None)
        )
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
        dev = torch.device("cuda")
        c = self.cfg
        rs = c.rope_scaling
        n_pos = c.max_position_embeddings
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
        self._prev_ids = None  # the next `on_step` writes every row
        iota = torch.arange(_UNIFORM_ROWS, device=dev)
        offsets = {L: (iota % L).to(torch.int32) for L in range(1, _UNIFORM_MAX_L + 1)}
        self._uniform_rows = {L: (iota // L, torch.stack((o, o - L))) for L, o in offsets.items()}
        self._pre_mix0 = torch.zeros(_UNIFORM_ROWS, self.hc, dtype=torch.float32, device=dev)
        self._pre_mix0[:, 0] = 1.0  # read only: every boundary writes its `pre` to a new tensor
        table = self.embed_tokens.weight
        self._embed_entry = bool(
            self.layers[0].engram is None
            and self.hc == 4
            and table.dtype == self.layers[0].attn_norm.dtype == torch.bfloat16
            and table.is_contiguous()
            and hc_embed_collapse_norm_capable(table.device, *table.shape)
        )
        if self._embed_entry:
            hc_embed_collapse_norm.prepare(table.device, *table.shape, self.norm_eps)

    @property
    def hist(self) -> torch.Tensor:
        return self.engram_slots.hist

    @property
    def req_slot(self) -> torch.Tensor:
        return self.engram_slots.req_slot

    def release_request_state(self, request_id: int) -> None:
        """Engine hook (completion, cancellation): the request's look-back row is free for the next request."""
        if self.engram_slots is not None:
            self.engram_slots.release(request_id)
        self._prev_ids = None

    def on_step(self, scheduled_requests, kvm) -> None:
        """Engine hook, outside graph capture: give every request of the step a history slot; a request new to this
        engine is seeded with its look-back tokens before the step's first position."""
        reqs = list(scheduled_requests.context_requests) + list(
            scheduled_requests.generation_requests
        )
        # every request the rank can hold has a row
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
                    # an Encoder replay's step starts at the replay start
                    p0 = int(
                        getattr(r, "context_current_position", 0)
                    ) - csa2_encoder_replay_tokens(r)
                else:
                    p0 = r.get_num_tokens(0) - 1
                # only the look-back tokens: `get_tokens` would marshal the request's whole history
                lo = max(0, p0 - look)
                toks = r.get_tokens_range(0, lo, p0) if p0 > lo else []
                for k, pos in enumerate(range(lo, p0)):
                    seed_slot.append(s)
                    seed_pos.append(pos % _RING)
                    seed_tok.append(int(toks[k]))
            slots.append(s)
        dev = self.hist.device
        n, k = max(len(slots), self._prev_reqs), len(seed_slot)
        # One upload through reused pinned staging: the rows' slots, then the seeds (flat ring index, token id).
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
        """Generation-only steps take `DecodeTarget` (device-side lengths, CUDA-graph safe); steps with context rows
        take `PrefillTarget`."""
        # a step on the engine's CUDA-graph metadata is decode at any width: its warm-up runs the forward it captures
        graph = bool(getattr(attn_metadata, "is_cuda_graph", False))
        decode = getattr(attn_metadata, "num_contexts", 1) == 0 and (
            step.n <= _PAGED_MAX_ROWS or graph
        )
        return self._decode if decode else self._prefill

    def mark_prologue_start(self, attn_metadata) -> None:
        """Engine hook behind a step's position correction: under the capture of a decode-only step, record where its
        Engram hash, lookups and embedding start; the position refresh that follows runs on the plans stream."""
        self._prologue_pending = False
        take = getattr(attn_metadata, "take_live_endpoint_fork", None)
        if take is not None:
            take()  # drop what an aborted capture left armed
        if (
            attn_metadata is not None
            and attn_metadata.num_contexts == 0
            and torch.cuda.is_current_stream_capturing()
            and not is_in_breakable_cuda_graph()
        ):
            self._prologue_event.record()
            self._prologue_pending = True
            fork = getattr(attn_metadata, "fork_live_endpoint_refresh", None)
            if fork is not None:
                fork(self._plans_stream)

    def forward(
        self,
        attn_metadata,
        input_ids=None,
        position_ids=None,
        inputs_embeds=None,
        lora_params=None,
        **kwargs,
    ) -> torch.Tensor:
        self._prologue_start = self._prologue_event if self._prologue_pending else None
        self._prologue_pending = False
        take = getattr(attn_metadata, "take_live_endpoint_fork", None)
        # the done event of the step's position refresh where it ran on the plans stream, or None
        live_refresh = take() if take is not None else None
        try:
            return self._forward_step(
                attn_metadata,
                input_ids,
                position_ids,
                inputs_embeds,
                lora_params,
                live_refresh=live_refresh,
                **kwargs,
            )
        finally:
            self._prologue_start = None

    def _forward_step(
        self,
        attn_metadata,
        input_ids=None,
        position_ids=None,
        inputs_embeds=None,
        lora_params=None,
        live_refresh: Optional[torch.cuda.Event] = None,
        **kwargs,
    ) -> torch.Tensor:
        if lora_params is not None:
            raise NotImplementedError("the DeepSeek-V4.1 modeling_v2 targets do not implement LoRA")
        # Encoder recovery: a context request whose Encoder pages were not kept recomputes its last Encoder rows before
        # its chunk; the plan is consumed only after the forward succeeds.
        requests = kwargs.get("context_requests")
        self._recovery = csa2_encoder_recovery(requests, len(attn_metadata.seq_lens))
        if self._recovery is not None and not self._recovery_logged and any(self._recovery[0]):
            self._recovery_logged = True
            hist = sum(csa2_encoder_replay_tokens(r) for r in requests)
            logger.info(
                f"DeepSeek-V4.1 tep16 Encoder recovery engaged: {hist} historical rows recomputed in this step"
            )
        try:
            out = self._forward(
                attn_metadata,
                input_ids,
                position_ids,
                inputs_embeds,
                lora_params,
                live_refresh=live_refresh,
                **kwargs,
            )
        finally:
            self._recovery = None
        if requests:
            csa2_complete_encoder_replay(requests)
        return out

    def _forward(
        self,
        attn_metadata,
        input_ids,
        position_ids,
        inputs_embeds,
        lora_params,
        live_refresh: Optional[torch.cuda.Event] = None,
        **kwargs,
    ) -> torch.Tensor:
        assert input_ids is not None, "the raw token ids (the Engram hashes them)"
        assert inputs_embeds is None, "this target serves text only (no image model in front)"
        # MV2-EXCEPTION(modelcore): the JIT compiles need the forward's device and stream outside any capture, which
        # the first (warm-up) forward is; each helper runs once per process and device.
        csa2_mxfp8_gemm_prewarm(input_ids.device)
        hc_mega_boundary_prewarm(input_ids.device, self.cfg.hidden_size)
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
        const_rows = (
            uniform
            and n <= _UNIFORM_ROWS
            and seq_lens[0] <= _UNIFORM_MAX_L
            and self._uniform_rows is not None
        )
        # A marked step hashes from the corrected position ids at the mark; they match the refreshed request rows.
        marked_hash = (
            self._prologue_start is not None
            and const_rows
            and position_ids is not None
            and position_ids.dtype == torch.int32
        )
        if live_refresh is not None and not (marked_hash and positions_read_behind_plans(n)):
            # this step reads the refreshed positions in the model stream's order
            torch.cuda.current_stream().wait_event(live_refresh)
            live_refresh = None
        self._step_inputs.record()  # ahead of the step's bookkeeping launches, which the hash does not need
        spans_ready = None
        if uniform:  # no host data baked into a captured step
            L = seq_lens[0]
            if const_rows:
                # load-time constants of the step's shape (views, no launch)
                tok_req, offsets = self._uniform_rows[L]
                tok_req = tok_req[:n]
                cs, ce, spans_ready = self._spans(positions, offsets[:, :n], live_refresh)
            else:
                tok_req = torch.arange(n, device=dev) // L
                cs = positions - (torch.arange(n, device=dev) % L).to(positions.dtype)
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
            # pinned, asynchronous uploads: nothing is read back from the device
            tok_req = maybe_pin_memory(torch.from_numpy(idx)).to(dev, non_blocking=True)
            first = maybe_pin_memory(torch.from_numpy(starts[:-1].astype(np.int64))).to(
                dev, non_blocking=True
            )
            cs = positions[first][tok_req]
            ce = cs + maybe_pin_memory(torch.from_numpy(lens)).to(dev, non_blocking=True).to(
                positions.dtype
            )
            bounds = [(int(starts[r]), int(starts[r + 1])) for r in range(nreq)]
        hash_positions = position_ids.reshape(-1)[:n] if marked_hash else positions
        step = _Step(
            n=n, nreq=nreq, positions=positions, tok_req=tok_req, cs=cs, ce=ce, bounds=bounds,
            uniform=uniform, capturing=capturing, const_rows=const_rows, hash_positions=hash_positions,
            spans_ready=spans_ready,
        )  # fmt: skip
        return self._select_target(step, attn_metadata).forward(
            self, step, attn_metadata, input_ids, **kwargs
        )

    def _spans(
        self, positions: torch.Tensor, offsets: torch.Tensor, live: Optional[torch.cuda.Event]
    ):
        """A uniform step's request spans `(cs, ce)` and their done event; behind a position refresh on the plans
        stream (`live`) they run on the spans stream."""
        if live is None:
            cs, ce = positions - offsets
            return cs, ce, None
        self._spans_stream.wait_event(live)
        with torch.cuda.stream(self._spans_stream):
            cs, ce = positions - offsets
            self._spans_ready.record()
        ce.record_stream(self._plans_stream)  # the owner plan reads them there
        return cs, ce, self._spans_ready

    def _run_layers(
        self, step: "_Step", ctx: StepCtx, attn_metadata, input_ids, **kwargs
    ) -> torch.Tensor:
        """Embedding, the Hyper-Connection layers and the final norm."""
        n = step.n
        x, pre_mix, prologue_done, entry = self._prologue(step, input_ids)
        engram = _EngramStep(None, {}, self.ll_gather)
        projections = self._engram_launch(engram, step, input_ids)
        if engram.ids is None:  # the Engram layers look up in place
            engram.ids = self._engram_hash(step, input_ids)
        if prologue_done is not None:  # join the prologue stream
            cur = torch.cuda.current_stream()
            cur.wait_event(prologue_done)
            x.record_stream(cur)
            # the join's edges must land on a plain launch: a PDL kernel would make them programmatic
            x.new_zeros(1)
        spec_metadata = kwargs.get("spec_metadata")
        if hasattr(spec_metadata, "context_capture_lens"):
            spec_metadata.context_capture_lens = None
        requests = kwargs.get("context_requests")
        if not (
            self.encoder_replay_enabled
            or csa2_uses_private_decoder_cache(self, attn_metadata.kv_cache_manager)
        ):
            requests = None
        plan = csa2_step_replay_plan(
            self, attn_metadata, bool(kwargs.get("all_token_states_required", True)), requests
        )
        st = _HcState(x, pre_mix, entry=entry)
        rows = None  # the step rows the decoder half runs, when the replay compacts them
        saved_counts = attn_metadata.all_rank_num_tokens
        a0 = self.layers[0].attn
        plans_ctx = ctx
        if (
            not prefetch_step_plans(
                ctx,
                a0.sources,
                a0.ratios,
                self._plans_stream,
                readers=(a0.side_stream, a0.weights_stream),
                spans_ready=step.spans_ready,
            )
            and step.spans_ready is not None
        ):
            # the layers read the refreshed positions and the spans on this stream
            torch.cuda.current_stream().wait_event(step.spans_ready)
        try:
            for i, layer in enumerate(self.layers):
                if plan is not None and i == self.decoder_replay_split:
                    st, ctx, rows = self._enter_decoder(layer, st, ctx, plan, attn_metadata)
                    if rows is not None and rows.numel() == 0:  # no row runs the decoder half
                        out = x.new_zeros(n, x.shape[-1])
                        break
                for project in projections.get(i, ()):
                    project()
                st = layer(st, ctx, attn_metadata, engram, spec_metadata, rows)
            else:
                out = self._close(st)
        finally:
            attn_metadata.all_rank_num_tokens = saved_counts
            join_owner_plan(plans_ctx)
        if plan is not None and hasattr(spec_metadata, "context_capture_lens"):
            spec_metadata.context_capture_lens = tuple(
                int(v) for v in plan.replay_seq_lens[: attn_metadata.num_contexts]
            )
        if rows is None or rows.numel() == 0:
            return out
        return out.new_zeros(n, out.shape[-1]).index_copy_(0, rows, out)

    def _close(self, st: _HcState) -> torch.Tensor:
        """The stream's collapse and the final norm."""
        closed = self.layers[-1].fused_close(st, self.norm)
        if closed is not None:
            return closed
        x = self._resolve(st)
        h = hc_pre(x, st.pre_mix)
        return flashinfer_rmsnorm(h, self.norm, self.norm_eps)

    def _resolve(self, st: _HcState) -> torch.Tensor:
        """The stream materialized (a deferred FFN post update applied)."""
        st.wait_coefficients()
        x = st.residual
        if st.deferred:
            x = hc_post_mapping(st.reduced_x_prev(), x, st.post, st.comb)
        return x

    def _enter_decoder(self, layer, st: _HcState, ctx: StepCtx, plan, attn_metadata):
        """The bounded-replay boundary: publish the owner layer's rows of every row, then keep only the plan's rows
        under its per-request SWA floors. -> (state, ctx, kept rows or None)"""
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
        floors = torch.zeros(ctx.nreq, dtype=torch.int64)
        floors[: len(plan.swa_floors)] = torch.tensor(plan.swa_floors, dtype=torch.int64)
        floors = maybe_pin_memory(floors).to(dev, non_blocking=True)
        if not plan.replays_local_tokens:  # every row is kept; the floors still apply
            return (
                _HcState(x, pre_mix),
                dataclasses.replace(ctx, published=True, floor=floors),
                None,
            )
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
        dctx = dataclasses.replace(
            ctx, pos=pos, rid=rid, cs=pos.index_select(0, first), ce=ce, segs=segs, topk=None, cands=None,
            published=True, floor=floors,
        )  # fmt: skip
        return _HcState(x, pre_mix), dctx, rows

    def _prologue(self, step: "_Step", input_ids: torch.Tensor):
        """-> (stacked residual `[n, hc, d]`, layer 0's `pre_mix`, the done event to join before layer 0 or None,
        layer 0's split attention entry or None)."""
        n = step.n
        pre_mix = self._pre_mix0[:n] if self._pre_mix0 is not None and n <= _UNIFORM_ROWS else None
        if pre_mix is None:
            pre_mix = torch.zeros(n, self.hc, dtype=torch.float32, device=input_ids.device)
            pre_mix[:, 0] = 1.0
        if (
            self._embed_entry
            and hc_embed_collapse_norm_takes(n)
            and input_ids.dtype == torch.int32
            and input_ids.is_contiguous()
            and self.layers[0]._split(n)
        ):
            x, h = hc_embed_collapse_norm(
                input_ids,
                self.embed_tokens.weight,
                pre_mix,
                self.layers[0].attn_norm,
                self.norm_eps,
            )
            return x, pre_mix, None, (x, h)
        if step.hash_positions is step.positions:
            h = token_embedding(self.embed_tokens, input_ids)
            return h.unsqueeze(1).repeat(1, self.hc, 1), pre_mix, None, None
        stream = self._prologue_stream
        stream.wait_event(self._prologue_start)
        with torch.cuda.stream(stream):
            h = token_embedding(self.embed_tokens, input_ids)
            x = h.unsqueeze(1).repeat(1, self.hc, 1)
            self._prologue_done.record()
        return x, pre_mix, self._prologue_done, None

    def _engram_hash(self, step: "_Step", input_ids: torch.Tensor) -> torch.Tensor:
        """-> the step's bucket-local hash ids `[n, engram layers, cols]`; updates the look-back ring."""
        eh = self.engram_hash
        if step.n <= ENGRAM_HASH_MAX_ROWS:  # one launch (decode sizes)
            return engram_lookback_hash(
                input_ids.contiguous(),
                step.hash_positions,
                step.tok_req,
                self.req_slot,
                eh.token_map,
                self.hist,
                eh.mults,
                eh.primes,
                eh.pad_id,
                True,  # layer-major: each Engram layer's ids contiguous for its lookup
            )
        return eh.lookback(
            input_ids, step.hash_positions, self.req_slot[step.tok_req].long(), self.hist
        )

    def _engram_launch(self, engram: "_EngramStep", step: "_Step", input_ids: torch.Tensor) -> dict:
        """Decode sizes: hash and look up on the Engram stream now; -> {loop index: [issue the projections]}, which fill
        `engram.kv`. Empty where the step is too wide for the peer-memory gathers."""
        layers = [layer for layer in self.layers if layer.engram is not None]
        if not layers or not all(
            layer.engram.precomputes(step.n, engram.gather) for layer in layers
        ):
            return {}
        # MV2-EXCEPTION(target): graph-captured vs eager is this step's input: only multi-stream (graph) steps look the
        # Engram rows up on their own stream.
        multi = do_multi_stream()
        stream = (
            self.aux_stream_dict[AuxStreamType.EngramPrecompute]
            if multi
            else torch.cuda.current_stream()
        )
        if step.hash_positions is not step.positions:  # a marked step: fork at the mark
            stream.wait_event(self._prologue_start)
        elif (
            step.const_rows
        ):  # the request rows are load-time constants: fork after the step's inputs
            stream.wait_event(self._step_inputs)
        else:  # the request rows were uploaded since
            stream.wait_stream(torch.cuda.current_stream())
        for t in (input_ids, step.hash_positions, step.tok_req):
            t.record_stream(stream)
        with torch.cuda.stream(stream):
            engram.ids = self._engram_hash(step, input_ids)
            ids = [engram.ids[:, layer.engram.hash_index].contiguous() for layer in layers]
        if multi and len(layers) == 2 and layers[1].layer_idx > _ENGRAM_SECOND_AT:
            return self._engram_deferred(engram, step, layers, ids, stream)
        looked = []
        for layer, layer_ids in zip(layers, ids):
            e = layer.engram
            looked.append(
                (layer.layer_idx, e, e.lookup_async(layer_ids, stream, e.events[0], ordered=True))
            )
        n = step.n

        def project():
            # The WKV shards' gather on the Engram stream has its grid capped: it spins beside the model stream's
            # all-reduce boundaries, which need free SMs on every rank.
            cur = torch.cuda.current_stream()
            embs = [emb for _, _, emb in looked]
            gather = engram.gather
            # where both pairs fit one gather slot, the lookup gather also runs on the Engram stream
            side = _engram_side_gather_takes(gather, n, looked)
            if side:
                with torch.cuda.stream(stream):
                    gathered = engram_ll_allgather_pair(
                        gather, embs[0], embs[1], max_programs=ENGRAM_SIDE_MAX_PROGRAMS
                    )
            else:
                for _, e, _ in looked:
                    cur.wait_event(e.events[0])
                if len(embs) == 2 and ll_allgather_pair_takes(
                    gather, n, embs[0].shape[1], embs[0].dtype
                ):
                    gathered = engram_ll_allgather_pair(gather, embs[0], embs[1])
                else:
                    gathered = [engram_ll_allgather(gather, emb) for emb in embs]
            shards = [
                e.project_async(g, stream, e.events[1], after_current=not side)
                for (_, e, _), g in zip(looked, gathered)
            ]
            if len(shards) == 2 and ll_allgather_pair_takes(
                gather, n, shards[0].shape[1], shards[0].dtype
            ):
                with torch.cuda.stream(stream):  # behind both projections
                    whole = engram_ll_allgather_pair(
                        gather, shards[0], shards[1], max_programs=ENGRAM_SIDE_MAX_PROGRAMS
                    )
                    for _, e, _ in looked:
                        e.events[1].record()
                for (idx, _, _), kv in zip(looked, whole):
                    kv.record_stream(cur)
                    engram.kv[idx] = (kv, True)
            else:
                for (idx, _, _), kv in zip(looked, shards):
                    engram.kv[idx] = (kv, False)

        return {_ENGRAM_PROJECT_AT: [project]}

    def _engram_deferred(self, engram: "_EngramStep", step: "_Step", layers, ids, stream) -> dict:
        """Both Engram layers on the Engram stream: the first ahead of loop 0, the second at `_ENGRAM_SECOND_AT`."""
        first, second = layers
        emb = first.engram.lookup_async(ids[0], stream, first.engram.events[0], ordered=True)

        def project_first():
            self._engram_side_project(engram, first, emb, stream)

        def project_second():
            self._engram_second.record()
            stream.wait_event(self._engram_second)
            e = second.engram
            looked = e.lookup_async(ids[1], stream, e.events[0], ordered=True)
            self._engram_side_project(engram, second, looked, stream)

        return {_ENGRAM_PROJECT_AT: [project_first], _ENGRAM_SECOND_AT: [project_second]}

    @staticmethod
    def _engram_side_project(engram: "_EngramStep", layer, emb: torch.Tensor, stream) -> None:
        """One Engram layer's head-shard gather, WKV projection and WKV gather on the Engram stream (gathers under the
        side grid cap); fills `engram.kv`."""
        e, gather, cur = layer.engram, engram.gather, torch.cuda.current_stream()
        with torch.cuda.stream(stream):
            heads = engram_ll_allgather(gather, emb, ENGRAM_SIDE_MAX_PROGRAMS)
        shard = e.project_async(heads, stream, e.events[1], after_current=False)
        with torch.cuda.stream(stream):
            kv = engram_ll_allgather(gather, shard, ENGRAM_SIDE_MAX_PROGRAMS)
            e.events[1].record()
        kv.record_stream(cur)
        engram.kv[layer.layer_idx] = (kv, True)

    def _step_ctx(self, step: "_Step", attn_metadata, segs, paged: bool) -> StepCtx:
        # a context step's Encoder recovery: per request its Global end and its SWA read floor
        hist_end = floor = None
        if not paged and self._recovery is not None:
            ends, floors = self._recovery
            hist_end = ends if any(ends) else None
            floor = maybe_pin_memory(torch.tensor(floors, dtype=torch.int64)).to(
                step.positions.device, non_blocking=True
            )
        swa = engine_swa_tables(attn_metadata, self.cfg.num_hidden_layers)
        return StepCtx(
            pos=step.positions, rid=step.tok_req, cs=step.cs, ce=step.ce, segs=segs,
            kvm=KvPools(attn_metadata.kv_cache_manager, swa), rope=self.rope,
            nreq=step.nreq, paged=paged, uniform=step.uniform,
            rows=None if step.uniform or not paged else tuple(b - a for a, b in step.bounds),
            floor=floor, hist_end=hist_end,
        )  # fmt: skip


@dataclass
class _EngramStep:
    """The step's Engram hash ids, the WKV projected ahead of its layers (layer index -> `(tensor, gathered)`) and the
    group's peer-memory gather."""

    ids: torch.Tensor
    kv: dict
    gather: object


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
    const_rows: bool = False  # `tok_req` is a view of load-time constants
    # [n] int32 positions the Engram hash reads: `positions`, or a marked step's corrected position ids
    hash_positions: Optional[torch.Tensor] = None
    # done event of `cs` / `ce` where they are written behind the step's position refresh
    spans_ready: Optional[torch.cuda.Event] = None

    def __post_init__(self) -> None:
        if self.hash_positions is None:
            self.hash_positions = self.positions


def _context_spans(step: "_Step", attn_metadata) -> list:
    """One past each request's last position: from the host's cached lengths for a step of context requests only, else
    read back from the step's device positions, which the host's lengths can lag."""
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


@PrefillCudaGraph.supported(when=lambda _: False, warning_if_not_support=True)
class PrefillTarget:
    """Steps with context rows, or too wide for the paged indexer."""

    def forward(
        self, core: ModelingV2Core, step: _Step, attn_metadata, input_ids, **kwargs
    ) -> torch.Tensor:
        assert not step.capturing, "only generation steps are captured"
        spans = _context_spans(step, attn_metadata)
        segs = [(a, b, r, int(spans[r])) for r, (a, b) in enumerate(step.bounds)]
        ctx = core._step_ctx(step, attn_metadata, segs=segs, paged=False)
        return core._run_layers(step, ctx, attn_metadata, input_ids, **kwargs)


@PrefillCudaGraph.supported(when=lambda _: False, warning_if_not_support=True)
class DecodeTarget:
    """Generation-only steps: lengths stay on the device (CUDA-graph safe)."""

    def forward(
        self, core: ModelingV2Core, step: _Step, attn_metadata, input_ids, **kwargs
    ) -> torch.Tensor:
        ctx = core._step_ctx(step, attn_metadata, segs=[], paged=True)
        return core._run_layers(step, ctx, attn_metadata, input_ids, **kwargs)


class ModelingV2DeepseekV41FlashNvfp4Sm107Tep16MoeTp4Ep4(
    SpecDecOneEngineForCausalLM[ModelingV2Core, PretrainedConfig]
):
    #: The step targets ``_select_target`` hands the steps to.
    step_targets = (PrefillTarget, DecodeTarget)
    #: The decode step's per-step copies (``device_copy``).
    copy_plan = DECODE_COPY_PLAN

    @property
    def runtime_hooks(self) -> RuntimeHooks:
        """The built-in step-loop hooks with the latency-bound decode step's host hooks; tuned tactics are merged across
        ranks, since rank r and r + 8 hold the same shards and must capture the same kernels."""
        spec_config = getattr(self, "spec_config", None)
        return dataclasses.replace(
            step_hooks(spec_config),
            **decode_host_hooks(spec_config),
            merge_tuned_tactics_across_ranks=True,
        )

    def __init__(self, model_config: ModelConfig):
        # what routing declines, for a construction routing did not see
        refused = tep8_refused(model_config)
        if refused:
            raise NoTarget(
                f"the deepseek_v41 sm107_tep16 target does not implement: {'; '.join(refused)}"
            )
        require_peer_memory(model_config)
        model_config = text_model_config(model_config)
        cfg = model_config.pretrained_config
        assert cfg is not None
        # The inherited shell builds the DSpark draft model and its worker from `speculative_config`.
        core = ModelingV2Core(model_config)
        super().__init__(
            core,
            model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
            shell_mapping=core.attn_mapping,
        )
        opt_into_small_m_gemm(self)

    def forward(self, *args, return_context_logits: bool = False, **kwargs) -> torch.Tensor:
        """Tell the core whether anything downstream reads non-final rows (`all_token_states_required`), which a
        bounded replay may not drop."""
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
        """Engine hook at admission: this target serves text only, so a context request with image input is refused."""
        refuse_image_request(request)

    def prepare_adp_inputs(
        self, attn_metadata, *, all_token_states_required: bool, requests=None
    ) -> None:
        """Engine hook before a breakable prefill graph's padding choice: fix which rows of each context chunk run the
        decoder half."""
        attn_metadata.decoder_replay_plan = csa2_replay_plan(
            self.model, attn_metadata, all_token_states_required, requests
        )

    def release_request_state(self, request_id: int) -> None:
        """Engine hook at a request's release: its Engram look-back row is freed for the next request."""
        self.model.release_request_state(request_id)

    def prepare_request_inputs(
        self, scheduled_requests, attn_metadata, promoted_context_request_ids
    ) -> None:
        """Engine hook, called outside graph capture before the step's inputs are built."""
        # The previous step's forward reads what this writes: write on the forward's own stream.
        stream = self.model._fwd_stream
        with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
            self.model.on_step(scheduled_requests, attn_metadata.kv_cache_manager)

    def load_weights(self, weights, *args, **kwargs) -> None:
        self.model.load(weights)
        load_head(self, weights)

    def post_load_weights(self) -> None:
        super().post_load_weights()
        self.model.post_load()
        worker = getattr(self, "spec_worker", None)
        gather = self.model.ll_gather
        mapping = getattr(worker, "mapping", None)
        # the worker checks over the replica's TP group, the group of this gather
        if gather is not None and mapping is not None and mapping.tp_size == gather.nranks:
            worker.enable_nonfinite_flags_op(
                functools.partial(nonfinite_flags_any_rank, gather), beside_passes=True
            )
