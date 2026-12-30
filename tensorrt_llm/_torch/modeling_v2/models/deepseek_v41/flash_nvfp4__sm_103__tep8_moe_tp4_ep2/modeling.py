# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: deepseek-v4.1-flash-nvfp4 / sm_103 / tep8, MoE tp4 x ep2 (the generation role).

DeepSeek-V4.1-Flash, modelopt MIXED_PRECISION export: 40 layers, hidden 5120,
64 query heads of dim 512 (one shared KV head), q-LoRA 1280, 384 routed experts
at top-6 plus one shared expert (intermediate 2304). Routed experts are NVFP4
(group 16); attention, shared experts and the engram projections are block-32
FP8 with UE8M0 scales; the head and the router are bf16.

The residual stream is `hc_mult = 4` parallel copies (Hyper-Connections). Each
sub-layer reads a collapse of the copies and writes back through a doubly
stochastic mix; the pre-mix a sub-layer computes is consumed by the *next*
one, so the loop carries `pre_mix` across layers exactly as the checkpoint's
reference does.

`tep8_moe_tp4_ep2` is `tensor_parallel_size: 8`, `moe_expert_parallel_size: 2` (so the
experts are 4-way tensor x 2-way expert parallel) and `enable_attention_dp: false`: every rank sees
the same tokens, attention heads and output groups are split 8 ways inside the CSA2 module, the
experts and the engram tables are sharded, and each rank runs its share of the shared expert (`K32SharedExpert` on the
checkpoint's bytes and 32x32 scales: a TP piece of its intermediate width, or a shard scaled by `shards / tp`) and adds
it to its routed partial sum before the layer's one all-reduce, which sums both. Dense weights and the mHC mixer keep
their stored values on both GPUs.

The same ModelCore serves TP16 on SM103 and SM107 (`tensor_parallel_size: 16`, `moe_expert_parallel_size: 4`): two
identical TP8 attention replicas (`ModelingV2Core.attn_mapping`), each with its own attention, head and draft, over
the experts split 4-way tensor x 4-way expert parallel, whose MoE-finalize boundary sums all 16 ranks.

Composition. Attention (`attention.py`), the routed experts, the shared expert, the Hyper-Connection mixes,
the clamped SwiGLU and the engram gate are built from entries: the family's own (`models/deepseek_v41/ops/
{attention,residual,moe,engram}`: `csa2_*`, `hc_*`, `dsv4_router_logits`, `dsv4_route_nvfp4_quant`,
`nvfp4_fp8_quantize`, `shared_expert_k32`, `engram_gate_fused` (stock's Engram gate),
`engram_lookback_hash`), the target's (`ops/`: `shared_expert_lowm`, `engram_ll_allgather`, `dsv4_route_tables`,
`csa2_q_norm`, `csa2_logits_schedule`) and the shared catalog's (`gemm/cublas_mm`, `norm/flashinfer_rmsnorm`,
`moe/fp4_block_scale_moe_runner`), with the engine's `CSA2CacheManager` as the
allocator of the cache pools. This file owns the trunk: the HC loop, routing, the engram branch (hash, table lookup),
weight routing and the registration shell. Not an entry: the engram n-gram hash and table lookup, the token embedding,
the engram's all-reduce/all-gather (the engine's), and the inherited `DecoderModel` / `DecoderModelForCausalLM` shells
(lm_head, logits gather, speculative worker).

Two execution paths, chosen per step by `ModelingV2Core._select_target`: `DecodeTarget` (generation-only steps of
at most `_PAGED_MAX_ROWS` rows with equal request lengths: the indexer reads lengths on the device, so the step is
CUDA-graph safe) and `PrefillTarget` (everything else: exact span per request, one host read each).

Bounded decoder replay (context steps; stock's `TRTLLM_V41_DECODER_BOUNDED_REPLAY`, on by default; the policy and the
plan are stock's own, `ops/attention/csa2_decoder_replay`). Layer 20, the last unpooled KV owner, publishes the
compressed KV and index keys of every row of a context chunk; from there to the last layer only the rows of the chunk
inside the final 140 tokens of its prompt run (queries, index selection, attention, experts), with the window of their
first rows truncated at the window start, and every generation row of a mixed step. Without attention DP the plan is
made in the forward, as stock's (`_plan_bounded_replay`); the engine's `prepare_adp_inputs` hook makes it ahead of a
breakable prefill graph's padding choice. Approximate across stacked SWA layers, as stock is. Requests that return
context logits (or other per-row outputs) and CUDA-graph steps run every row, as in stock.

Engram look-back and speculative decoding:

* engram hashes read the n-gram look-back from a device-side ring of recent token ids per request
  (graph-safe, correct under the overlap scheduler and speculative rollback); an engine hook
  seeds it for requests new to the engine;
* the speculative (DSpark) draft model and worker are the engine's (`SpecDecOneEngineForCausalLM` builds them
  from `speculative_config`; the draft stages live in the same checkpoint, `mtp.*`); this target only captures
  the residual stream the draft reads. In the low-latency decode the LM head gathers the vocabulary shards of the
  verify rows and of the draft block over peer memory; on TP16 each rank projects half of its shard and the 16
  halves are gathered, over the multicast logit gather where every rank has it (`_ReplicaLogits`).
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
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_remote_tail import (
    SOURCE,
    csa2_disagg_role,
    csa2_remote_tail_floors,
    csa2_remote_tail_mode,
    csa2_remote_tail_policy,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope import (
    csa2_rope_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_sparse_decode import (
    csa2_direct_decode_cluster16_fits,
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
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_image_rows import (
    engram_image_rows,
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
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.dsv4_route_image import (
    dsv4_route_nvfp4_quant_image,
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
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_collapse import hc_collapse
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_lowm import (
    hc_lamport_group_fits,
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
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.vision.image_model import (
    DeepseekV41ImageModel,
    refuse_image_request,
    refuse_image_step,
)
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.models.modeling_utils import DecoderModel
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph.context import is_in_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.speculative.dspark import DSparkSpecMetadata
from tensorrt_llm._torch.speculative.dspark_v41 import DSv41DSparkWorker
from tensorrt_llm._torch.speculative.vocab_parallel import is_vocab_sharded_lm_head
from tensorrt_llm._torch.utils import AuxStreamType, decode_stream_priority
from tensorrt_llm._utils import get_sm_version, maybe_pin_memory
from tensorrt_llm.logger import logger

from ..common import Fp8Rows, KvPools, opt_into_small_m_gemm, text_model_config
from ..engram_hash import ENGRAM_RING, EngramHash, engram_buckets
from ..limits import checkpoint_dir, require_peer_memory, tep8_refused
from ..loaders import load_head
from ..ops.engram.engram_ll_allgather import (
    engram_ll_allgather,
    ll_allgather_takes,
    ll_allgather_workspace,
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
from ..ops.moe.shared_expert_lowm import shared_expert_lowm_serves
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
from .kernels.tp16_logit_gather import Tp16LogitGather
from .ops.comm.tp16_logit_gather import tp16_logit_gather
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
from .ops.spec.verify_row_flag import verify_row_flag

_BLOCK = 32  # FP8 block edge of the checkpoint's dense weights
_HC_POST_MULT = 2.0  # post-mix scale of the Hyper-Connections (`post = 2 * sigmoid(.)`)
# Shared-memory carveout (%) of the one-launch mHC coefficients where the decode shared expert is split.
_SPLIT_FMA_SMEM_CARVEOUT = 0
# The engram tables stay in pinned host memory that the lookup kernel reads through UVA, as the engine's
# `ShardedFp8MultiHeadEmbedding` does; processes of one node that pass the same `share_key` map one copy.
# The loop index before which both Engram layers' WKV shards are projected: the built-in sm_103 TP4 / TP8 decode
# schedule (`_engram_projection_schedule = {0: (1, 14)}`: one gather of both lookups, both projections, one gather of
# both WKV shards); the lookups start with the step.
_ENGRAM_PROJECT_AT = 0
# TP16 on SM107: loop index that issues the second Engram layer's lookup, gathers and projection (Engram stream).
_ENGRAM_SECOND_AT = 4
# TP16 on SM107: low-M weight boundary that takes a rank's whole Engram WKV shard in one launch.
_WKV_WHOLE_LOWM_BYTES = 20 << 20  # 20 MiB
# SM103 LL decode: loop index that issues the second Engram layer's projection, once the first layers are queued.
_ENGRAM_STAGGER_AT = 3
# SM103 LL decode: the layer whose indexer full-logits launch that projection forks after (the first index source).
_ENGRAM_STAGGER_AFTER_LOGITS_OF = 2
# The rows of an LL decode step: one request's token and its five drafts.
_LL_ROWS = 6
# The TP16 LL head's 16-rank gather: room for six rows of a half shard (8080 BF16 columns).
_REPLICA_SHARD_BYTES = 128 * 1024  # 128 KiB
_RING = ENGRAM_RING  # positions of history per slot (the family's ring)
_MAX_REQS = 4096
# `on_step` writes up to this many values (rows and look-back seeds) by fills on a one-request generation server
_FILL_SEEDS = 4
_UNIFORM_ROWS, _UNIFORM_MAX_L = (
    4096,
    16,
)  # uniform steps whose request rows / in-request offsets are load-time constants
# query rows of an eager generation step on the paged path (the fused indexer has no row cap; a CUDA-graph step takes
# it at any width)
_PAGED_MAX_ROWS = 4096


_STEP_PLANS_LOGGED: set = set()


def _log_step_plans(n: int, after_refresh: bool) -> None:
    """One path note per step form: its window and owner plans run on their own stream (the dispatch proof)."""
    if (n, after_refresh) not in _STEP_PLANS_LOGGED:
        _STEP_PLANS_LOGGED.add((n, after_refresh))
        logger.info(
            f"V41 tep8 step plans: {n}-row generation step: the window and owner plans run on their own stream "
            + (
                "behind the step's position refresh, which runs there too"
                if after_refresh
                else "from the step's start"
            )
        )


_EMBED_ENTRY_LOGGED: set = set()


def _log_embed_entry(n: int) -> None:
    if n not in _EMBED_ENTRY_LOGGED:
        _EMBED_ENTRY_LOGGED.add(n)
        logger.info(
            f"modeling_v2 deepseek_v41 tep8: {n}-row step: the embedding, the stacked residual and layer 0's attention "
            "entry norm run as one launch on the model stream"
        )


_ENGRAM_SIDE_GATHER_LOGGED: set = set()


def _log_engram_side_gather(n: int) -> None:
    if n not in _ENGRAM_SIDE_GATHER_LOGGED:
        _ENGRAM_SIDE_GATHER_LOGGED.add(n)
        logger.info(
            f"modeling_v2 deepseek_v41 tep8: {n}-row step: the Engram head-shard lookup gather runs on the Engram "
            f"stream (grid cap {ENGRAM_SIDE_MAX_PROGRAMS}), off the model stream's layer 0"
        )


_ENGRAM_DEFER_LOGGED: set = set()


def _log_engram_defer(n: int) -> None:
    if n not in _ENGRAM_DEFER_LOGGED:
        _ENGRAM_DEFER_LOGGED.add(n)
        logger.info(
            f"modeling_v2 deepseek_v41 tep8: {n}-row step: the second Engram layer's lookup and projection are issued "
            f"at layer {_ENGRAM_SECOND_AT} on the Engram stream (gathers capped at {ENGRAM_SIDE_MAX_PROGRAMS})"
        )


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

    # The table is built in `load`, after the loader's post-init check: the module tells it that the pinned host
    # table is filled in place, which only the regular load_format=AUTO checkpoint load does.
    _requires_regular_checkpoint_loading = True

    # Engine hook read by the decode-graph warmup (`warmup.py`): a model holding a module with this flag tunes and
    # dispatches its MXFP8 `Linear`s to FlashInfer inside decode CUDA graphs. Stock sets it on its Engram WKV
    # (`EngramFp8Projection`); this target's own GEMMs are entries, so the flag's effect here is on the engine's DSpark
    # drafter, whose MXFP8 projection then runs the tuned FlashInfer GEMM as in stock.
    _use_flashinfer_mxfp8_decode_graph_default = True

    def __init__(self, cfg, mapping, hash_index: int, whole_wkv: bool = False):
        super().__init__()
        self.mapping = mapping
        self.hash_index = hash_index
        # the decode WKV shard as one low-M launch (`_WKV_WHOLE_LOWM_BYTES`)
        self.whole_wkv = whole_wkv
        # the SM103 one-request decode: its low-M launches take the swapped two-tile form (set at load)
        self.sm103_ll = False
        self.hc = cfg.hc_mult
        self.dim = cfg.hidden_size
        self.head_dim = cfg.engram_head_dim
        self.cfg = cfg  # the checkpoint's quantization config picks the table format at load (`engram_table_mxfp4`)
        self.rows = cfg.engram_num_embeddings[hash_index]
        self.eps = cfg.rms_norm_eps
        self.cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads
        self.bucket_sizes = engram_buckets(cfg)[1][hash_index]
        # The table stays FP8 as stored, in pinned host memory (see `load`).
        self.table = None
        self.wkv = None
        self.wkv_q = self.wkv_cols = self.alpha = self.gate_w = None  # see `load`
        self.wkv_whole = None  # this rank's WKV shard as one operand (`prepare_whole`), or None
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
        # stock's MXFP4 Engram tables: E2M1 pairs, D / 2 bytes a row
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
                f"the deepseek_v41 tep8 target does not implement: {prefix}wkv.weight in {w.dtype} (the engram wkv "
                "is E4M3 in the checkpoint)"
            )
        self.wkv = w.contiguous()
        self.wkv_s = mxfp8_row_scales(s, tuple(w.shape))
        self.wkv_sw = mxfp8_swizzled_scales(self.wkv_s)
        self.wkv_alpha = torch.ones(1, dtype=torch.float32, device=device)
        # This rank's contiguous `out / tp` WKV rows in the checkpoint's own MXFP8 (E4M3 bytes, the 32x32 UE8M0 tiles
        # expanded to per-row 1x32 scales): the decode path projects only these columns and gathers the shards.
        out_f, in_f = w.shape
        if out_f % self.mapping.tp_size == 0 and (out_f // self.mapping.tp_size) % 128 == 0:
            rows = out_f // self.mapping.tp_size
            r0 = self.mapping.tp_rank * rows
            scales = self.wkv_s
            # the WKV shard whole or in two 128-row-tile parts: (E4M3 [part, in], scales, swizzled scales)
            cut = rows // 2 // 128 * 128
            bounds = (
                [(r0, r0 + rows)] if self.whole_wkv else [(r0, r0 + cut), (r0 + cut, r0 + rows)]
            )
            self.wkv_q = []
            for a, b in bounds:
                ws = scales[a:b].contiguous()
                self.wkv_q.append(
                    (w.view(torch.float8_e4m3fn)[a:b].contiguous(), ws, mxfp8_swizzled_scales(ws))
                )
            self.wkv_cols = rows
            self.alpha = torch.ones(1, dtype=torch.float32, device=device)
        self.q_weight.data.copy_(weights[prefix + "q_weight"])
        self.k_weight.data.copy_(weights[prefix + "k_weight"])
        self.gate_w = (self.q_weight.float() * self.k_weight.float()).contiguous()

    def _lookup(self, ids: torch.Tensor) -> torch.Tensor:
        """ids [m, cols] bucket-local -> [m, cols, head_dim] bf16, partial:
        what this rank's table shard does not hold is 0.

        The table's UVA kernel reads the pinned host rows and dequantizes them in one pass. Under head
        sharding it returns only this rank's heads, which are placed at their columns.
        """
        out = self.table(ids)
        if out.shape[1] == self.cols:
            return out
        full = out.new_zeros(ids.shape[0], self.cols, self.head_dim)
        full[:, self.table.head_start : self.table.head_start + out.shape[1]] = out
        return full

    # ---- decode sizes: the engine's precomputed path (lookup and projection ahead of the layer, peer-memory gathers)
    def precomputes(self, n: int, gather) -> bool:
        """Whether a step of `n` rows takes the precomputed path: head-sharded table, this rank's WKV column shard, and
        both shards fit the peer-memory gather. Reads only shapes, so every rank of the group decides alike."""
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
        """This rank's heads of the table rows `[n, local_heads * head_dim]`, looked up on `stream` (half the SMs, as
        the engine's background lookup), `done` recorded after. `ordered`: `ids` were produced on `stream` (no wait for
        this stream's work)."""
        if not ordered:
            stream.wait_stream(torch.cuda.current_stream())
        ids.record_stream(
            stream
        )  # read on `stream` after this step's code drops it: keep the allocator off it until then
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
            if self.whole_wkv:
                kv = csa2_mxfp8_linear(
                    emb,
                    *self.wkv_q[0],
                    self.alpha,
                    lowm_max_weight_bytes=_WKV_WHOLE_LOWM_BYTES,
                    sm103_ll=self.sm103_ll,
                )
            else:
                # the shard in two parts: each fits the low-M kernel's weight cap (exact bf16-activation products)
                kv = torch.cat(
                    [
                        csa2_mxfp8_linear(emb, w, ws, wsw, self.alpha, sm103_ll=self.sm103_ll)
                        for w, ws, wsw in self.wkv_q
                    ],
                    dim=1,
                )
            done.record()
        kv.record_stream(cur)
        return kv

    def whole_fits(self) -> bool:
        """Whether one low-M launch takes this rank's whole WKV shard (`_WKV_WHOLE_LOWM_BYTES`). Shapes only."""
        return self.wkv_q is not None and self.wkv_cols * self.wkv.shape[1] <= _WKV_WHOLE_LOWM_BYTES

    def prepare_whole(self) -> None:
        """At load: this rank's WKV shard as one operand for `project_whole` (views of `wkv` and `wkv_s`)."""
        r0 = self.mapping.tp_rank * self.wkv_cols
        w, ws = self.wkv[r0 : r0 + self.wkv_cols], self.wkv_s[r0 : r0 + self.wkv_cols]
        self.wkv_whole = (w, ws, mxfp8_swizzled_scales(ws))

    def project_whole(self, emb: torch.Tensor) -> torch.Tensor:
        """This rank's WKV columns `[n, out / tp]` of the gathered lookup `emb` in one launch, on the current stream."""
        return csa2_mxfp8_linear(
            emb,
            *self.wkv_whole,
            self.alpha,
            lowm_max_weight_bytes=_WKV_WHOLE_LOWM_BYTES,
            sm103_ll=self.sm103_ll,
        )

    def forward_precomputed(
        self, x: torch.Tensor, kv: tuple, gather, projected: torch.cuda.Event
    ) -> torch.Tensor:
        """x [n, hc, d] -> x + gate * value, from the projected WKV `kv = (tensor, gathered)`: the whole `[n, out]` WKV
        when the pair gather took both shards on the Engram stream, else this rank's `[n, out / tp]` shard, gathered
        here on the model stream (the built-in `_EngramKvPairShard` / `_EngramKvShard`)."""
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
        """`forward_precomputed` and the attention entry's collapse norm of the gated stream in one launch
        (`engram_gate_collapse_norm`) -> (residual, the attention's normalized input)."""
        torch.cuda.current_stream().wait_event(projected)
        kv, gathered = kv
        if not gathered:
            kv = engram_ll_allgather(gather, kv)
        return engram_gate_collapse_norm(
            x.contiguous(), kv, self.gate_w, self.eps, pre_mix, norm_weight, norm_eps
        )

    def forward(self, x: torch.Tensor, ids: torch.Tensor, all_rank_num_tokens) -> torch.Tensor:
        """x [n, hc, d]; ids [n, cols] -> x + gate * value. Every rank holds the same tokens (attention TP): the
        shards' partial lookups are summed over the group."""
        emb = engine_allreduce(self.allreduce, self._lookup(ids))
        kv = csa2_mxfp8_linear(
            emb.flatten(-2),
            self.wkv,
            self.wkv_s,
            self.wkv_sw,
            self.wkv_alpha,
            sm103_ll=self.sm103_ll,
        )
        # stock's gate at every step size (`engram_gate` with the cached norm product, the residual added in fp32), as
        # the precomputed path: the family's two-norm Triton gate reduces in another order (bf16 ulps on a few rows)
        return engram_gate_fused(
            x.contiguous(), kv, self.q_weight, self.k_weight, self.gate_w, self.eps
        )


_SF_VEC = 16
_MOE_MAX_T = 8192  # the runner's certified token column
# The routing the runner is told, as the engine's DeepSeek-V4 MoE tells it (`DeepSeekV4MoeRoutingMethod`: type
# DeepSeekV3, the kernels having no V4 type; the gate's n_group = topk_group = 1 when the checkpoint has none; its
# routed scaling): the ids and weights are ours either way, but the runner's own routing (tactics off the tables) and
# the autotuner's dummy routing follow it -- with the Renormalize type the dummy spread six picks per row over all
# experts and the tuner timed, and chose tactics for, a load the decode steps never see.
_ROUTING_METHOD, _N_GROUP, _TOPK_GROUP = 2, 1, 1
_ACT_TYPE_SWIGLU = 0


def _moe_chunk_sizes(total: int) -> list:
    full, rest = divmod(total, _MOE_MAX_T)
    return [_MOE_MAX_T] * full + ([rest] if rest else [])


def _dynamic_ep_sizes(tp_size: int) -> tuple:
    """The MoE EP sizes whose calls split their experts dynamically: two ranks, and four only where the layer's
    `tp_size`-rank MoE-finalize group all-reduces itself (`hc_lamport_group_fits`)."""
    return DYNAMIC_EP_SIZES if hc_lamport_group_fits(tp_size) else (2,)


class _Moe(nn.Module):
    """Routed experts: sqrtsoftplus routing (bias picks, raw scores weigh) and the NVFP4 grouped
    GEMMs of `fp4_block_scale_moe_runner`.

    Experts are split `moe_ep_size` ways (a contiguous window each) and each expert's intermediate
    width `moe_tp_size` ways, so every rank holds a partial sum. Every rank holds the same tokens (attention TP):
    run and hand back the partial sum; the layer reduces it together with the shared expert's.

    With `dynamic` (the built-in model's dynamic expert parallelism,
    `ConfigurableMoE._dynamic_expert_parallelism_applies`;
    `dynamic_ep_applies`) every rank holds its MoE-TP shard of all the experts (`held` = every expert from 0), and a
    decode call on routing tables runs this EP rank's home-first share of the experts it uses (`moe_ep_size` 2, or 4
    over the TP16 layout's 16 ranks); every other call runs the static window through views of the weights.
    """

    def __init__(self, cfg, mapping, dynamic: bool = False):
        super().__init__()
        self.cfg, self.topk = cfg, cfg.num_experts_per_tok
        self.tp, self.tp_rank = mapping.moe_tp_size, mapping.moe_tp_rank
        self.local = cfg.n_routed_experts // mapping.moe_ep_size
        self.offset = mapping.moe_ep_rank * self.local
        # the route launch's (rank, N) of the dynamic split (`dynamic_ep_of`), None: the static window
        self.dynamic_rank = (mapping.moe_ep_rank, mapping.moe_ep_size) if dynamic else None
        # The experts whose weights this rank holds: its static window, or with the dynamic split all of them.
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
        self.register_parameter("gate_bias_vl", None)
        self.fc1_w = buf(e, 2 * i, h // 2, dtype=u8)
        self.fc1_s = buf(e, 2 * i, h // _SF_VEC, dtype=f8)
        self.fc2_w = buf(e, h, i // 2, dtype=u8)
        self.fc2_s = buf(e, h, i // _SF_VEC, dtype=f8)
        self.o1, self.o1_gate, self.o2, self.clamp = (buf(e, dtype=f32) for _ in range(4))
        self.g1 = buf(1, dtype=f32)
        self._table_tile: dict = {}  # rows -> the routing-table tile the runner's tactic ran on (see `_run_on_tables`)
        # Unfinalized calls of `LOWM_MIN_ROWS` up to this many rows run the SM107 CuTe pair on tile-8 tables, fixed at
        # load from the device and expert geometry (the dynamic split's batch-1 decode); 0: the runner.
        self.lowm_rows = (
            LOWM_MAX_ROWS if dynamic and lowm_moe_serves(get_sm_version(), h, i, e) else 0
        )
        # Unfinalized quantized calls of up to this many rows route inside the pair's FC1 (set in `post_load`); 0: none.
        self.fold_rows = 0
        self.fold_flag: Optional[torch.Tensor] = (
            None  # the layer's fold generations (int32 [2]), made at load
        )
        # Shared Lamport FC2 buffer that the MoE-finalize boundary polls; set in `_Layer.post_load`, None: none.
        self.lamport_fc2: Optional[torch.Tensor] = None
        # Six-row runner calls of the dynamic split take the SM103 CuTe FC1 and FC2 pair (the runner's
        # `sm103_decode_pair`): fixed at load (`post_load`).
        self.sm103_pair = False
        # Six route-only rows of the EP4 split route in one cluster (`dsv4_route_tables`): fixed at load (`post_load`).
        self.one_cluster_ep4 = False

    def post_load(self, sm103: bool = False, tp16_ll_decode: bool = False) -> None:
        """Declare the SM103 pair and the EP4 one-cluster routing (`sm103`: the GPU is SM103; `tp16_ll_decode`: the
        low-latency TP16 decode, whose EP4 split takes both), fix the folded rows and compile the SM107 CuTe pair's
        kernels now (a CUDA-graph capture cannot), on tables that assign no work and, for the fold, on a flag of their
        own."""
        size = self.dynamic_rank[1] if self.dynamic_rank is not None else 0
        self.sm103_pair = (size == 2 and sm103) or (size == 4 and tp16_ll_decode)
        self.one_cluster_ep4 = size == 4 and tp16_ll_decode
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
        """Whether an unfinalized call of `n` rows writes its FC2 rows into `lamport_fc2`: the CuTe pair's calls on a
        layer whose MoE-finalize boundary polls them."""
        return (
            self.lamport_fc2 is not None
            and LOWM_MIN_ROWS <= n <= self.lowm_rows
            and routing_tables_fit(n, self.local, self.cfg.n_routed_experts)
        )

    def _fc2_out(self, n: int, lamport: bool) -> tuple:
        """The pair's `(lamport_out, fc2_reserve_sms)` for a call of `n` rows."""
        return (self.lamport_fc2, rsar_fc2_reserve_sms(n)) if lamport else (None, 0)

    def _run_folded(self, chunk: torch.Tensor, xq, flag: torch.Tensor, lamport: bool = False):
        """`_run_on_tables` with the routing folded into the CuTe pair's FC1: the router keys launch, then the pair,
        whose FC1 writes the tables, ids and weights the route launch would have."""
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
        """Whether a step of `n` rows routes on the tables from rows the FFN boundary quantized (stock's
        `try_fused_route` after the boundary's NVFP4 copy): the routing launch then only routes."""
        return routing_tables_fit(n, self.local, self.cfg.n_routed_experts)

    def _window(self, t: torch.Tensor) -> torch.Tensor:
        """The static EP window's slice of a per-expert operand (a view; the operand itself when that is all it
        holds)."""
        return (
            t
            if self.held == self.local
            else t.narrow(0, self.offset - self.held_offset, self.local)
        )

    def _run_on_tables(
        self,
        chunk: torch.Tensor,
        finalize: bool,
        xq=None,
        lamport: bool = False,
        router_logits: Optional[torch.Tensor] = None,
    ):
        """Decode sizes: the routing launch also writes the runner's routing tables for this rank's expert window;
        unfinalized calls of `LOWM_MIN_ROWS`..`lowm_rows` rows run the CuTe pair (`lamport`: Lamport FC2 rows).
        `router_logits`: `chunk`'s router projection, already launched."""
        n = chunk.shape[0]
        if not finalize and xq is not None and LOWM_MIN_ROWS <= n <= self.fold_rows:
            return self._run_folded(chunk, xq, self.fold_flag, lamport)
        lowm = not finalize and LOWM_MIN_ROWS <= n <= self.lowm_rows
        tile = self._table_tile.get(n)
        tiles = [LOWM_TILE] if lowm else (list(ROUTING_TABLE_TILES) if tile is None else [tile])
        logits = (
            router_logits
            if router_logits is not None
            else dsv4_router_logits(chunk, self.gate_weight)
        )
        if (
            xq is not None
        ):  # the FFN boundary wrote the NVFP4 rows (`self.g1`): the launch only routes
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
                self.one_cluster_ep4,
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
            cute_fc2=not finalize,  # as the built-in decode MoE: FC1-only TRTLLM-Gen run plus the CuTe DSL FC2
            # the expert GEMMs' grids bounded by the tables, and the dynamic split over every held expert
            routing_max_ctas=routing_table_max_ctas(n, self.topk, experts, dyn),
            dynamic_experts=experts if dyn is not None else 0,
            cute_pair=self.sm103_pair,
        )  # fmt: skip
        if finalize:
            return out, topk_w
        perm, used = table_permutation(out, tables, tiles, n, self.topk)
        # MV2-EXCEPTION(modelcore): the tile the runner's tactic takes for `n` rows is known only after a run on every
        # tile reports it; eager steps (the warm-up runs after the autotuner, and steps past the graph sizes) record
        # what the tactic took, as the built-in decode MoE does. MV2-EXCEPTION(target): whether this step is being
        # CUDA-graph captured is this step's input; a capture replays the tile its warm-up runs settled on.
        if not torch.cuda.is_current_stream_capturing():
            if used is None:
                self._table_tile.pop(n, None)
            else:
                self._table_tile[n] = used
        return [out[0], out[1], perm], topk_w

    def _run(
        self,
        chunk: torch.Tensor,
        finalize: bool,
        xq=None,
        image: Optional[torch.Tensor] = None,
        lamport: bool = False,
        router_logits: Optional[torch.Tensor] = None,
    ):
        if image is None and routing_tables_fit(
            chunk.shape[0], self.local, self.cfg.n_routed_experts
        ):
            return self._run_on_tables(chunk, finalize, xq, lamport, router_logits)
        # Routing and the NVFP4 quantization of the rows in one launch (row-major scales, as the runner reads them).
        logits = (
            router_logits
            if router_logits is not None
            else dsv4_router_logits(chunk, self.gate_weight)
        )
        if image is not None:
            assert self.gate_bias_vl is not None, "an image step needs the vision routing bias"
            topk_ids, topk_w, xq, xsf = dsv4_route_nvfp4_quant_image(
                logits,
                self.gate_bias,
                self.gate_bias_vl,
                image,
                chunk,
                self.g1,
                self.topk,
                self.cfg.routed_scaling_factor,
            )
        else:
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

    def _experts(self, x: torch.Tensor, image: Optional[torch.Tensor] = None) -> torch.Tensor:
        sizes = _moe_chunk_sizes(x.shape[0])
        chunks = torch.split(x, sizes, dim=0)
        imgs = (None,) * len(chunks) if image is None else torch.split(image, sizes, dim=0)
        parts = [self._run(chunk, True, image=im)[0][0] for chunk, im in zip(chunks, imgs)]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def experts_unfinalized(
        self,
        x: torch.Tensor,
        xq=None,
        lamport: bool = False,
        router_logits: Optional[torch.Tensor] = None,
    ):
        """-> (expert rows `[P, h]`, routing weights `[n, topk]`, row per (token, slot) or -1), routed and uncombined
        for the next boundary's all-reduce to finalize; one chunk only. `lamport`: Lamport FC2 rows;
        `router_logits`: `x`'s router projection, already launched."""
        assert x.shape[0] <= _MOE_MAX_T
        out, topk_w = self._run(x, False, xq, lamport=lamport, router_logits=router_logits)
        return out[0], topk_w, out[2]

    def forward(
        self, x: torch.Tensor, all_rank_num_tokens, image: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self._experts(
            x.contiguous(), image
        )  # this rank's partial sum: the layer's all-reduce completes it


@dataclass
class _HcState:
    """The residual stream between layers.

    `pre_mix` is the previous sub-layer's `pre`, which the next boundary collapses with. A *deferred* state
    (`post` is set) has not applied the last FFN's post update yet: `x_prev` is that FFN's output, a
    tensor-parallel partial sum (a `MoeUnfinalized` when the next boundary also does the top-k combine) until
    `reduced_x_prev` all-reduces it with `allreduce`, and the next layer's boundary kernel folds the update in,
    so the stream is never materialized in between. `coeff_event` marks coefficients still being computed on
    the side stream.
    """

    residual: torch.Tensor  # [n, hc, d] bf16
    pre_mix: torch.Tensor  # [n, hc] fp32
    post: Optional[torch.Tensor] = None  # [n, hc] fp32
    comb: Optional[torch.Tensor] = None  # [n, hc, hc] fp32
    x_prev: Optional[torch.Tensor] = None  # [n, d] bf16 or MoeUnfinalized
    allreduce: Optional[Callable] = None  # set while x_prev is still a partial sum
    coeff_event: Optional[torch.cuda.Event] = None
    # (residual, normalized input) of the next layer's split attention entry where a launch ahead computed them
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
            self.x_prev = self.allreduce(self.x_prev)  # a layer's `_reduce` / `_reduce_unfinalized`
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
            )  # `hc_boundary.prepare_weight(fn)`, built after the weights are loaded
        spec = getattr(model_config, "spec_config", None)
        # the built-in model's dynamic expert parallelism (it opts in with `moe_dynamic_ep`): batch-1 workers at MoE EP
        # 2, and at MoE EP 4 the TP16 layout's 16 ranks where their MoE-finalize boundary sums itself
        # (`_dynamic_ep_sizes`)
        self.moe = _Moe(
            cfg,
            self.mapping,
            dynamic_ep_applies(
                getattr(model_config, "max_batch_size", None),
                spec.tokens_per_gen_step if spec is not None else 1,
                bool(self.mapping.enable_attention_dp),
                self.mapping.moe_ep_size,
                self.mapping.moe_tp_size,
                sizes=_dynamic_ep_sizes(self.mapping.tp_size),
            ),
        )
        self.tp = attn_mapping.tp_size
        self.count_shared = attn_mapping.pp_rank == 0
        # The checkpoint's E4M3 bytes and 32x32 scales (as per-row K32 codes) on SM103 and SM107 alike.
        self.shared = K32SharedExpert(
            self.dim, cfg.moe_intermediate_size, cfg.swiglu_limit, self.tp
        )
        # A replica that adds no shared expert to the group's sum (`count_shared` False) skips it on its decode piece
        # path (no tuner there): its partial is this zero buffer, made in `post_load`; None: it runs.
        self._zero_shared: Optional[torch.Tensor] = None
        # TP16 on SM107: (start, width) of this replica's decode-piece columns at SPLIT_ROWS; None: no split
        self._shared_range: Optional[tuple] = None
        # TP16 on SM107: Engram split steps of <= 8 rows fuse the gate with the entry's collapse norm (set at load)
        self._engram_entry = False
        self.engram = (
            _Engram(
                cfg,
                attn_mapping,
                engram_slot,
                whole_wkv=get_sm_version() == 107 and self.mapping.tp_size == 2 * self.tp,
            )
            if engram_slot is not None
            else None
        )
        # Attention and the FFN hand back partial sums over the tensor-parallel group; this layer reduces
        # them with the engine's all-reduce (multi-node NVLink one-/two-shot kernels, not NCCL).
        self.attn.side_stream = (aux_stream_dict or {}).get(AuxStreamType.Attention)
        self.attn.weights_stream = (aux_stream_dict or {}).get("csa2_index_weights")
        self.lamport = None
        self.attn_lamport = None
        # Whether the split FFN-entry boundary takes the attention's O-B (`attn_lamport` set up, `post_load`): a decode
        # step of the low-M pair then hands it the O-A latent, and its launch projects, reduces and finishes
        self.o_b_in_boundary = False
        self._coeff_stream = (aux_stream_dict or {}).get(AuxStreamType.MhcCoefficients)
        self._fma = None  # {"attn" | "ffn": (weight, ticket)} of the one-launch coefficients, built by `post_load`
        self._fma_carveout: Optional[int] = (
            None  # their carveout, fixed by `post_load` (None: the default)
        )
        self._events = {
            k: (torch.cuda.Event(), torch.cuda.Event()) for k in ("attn", "ffn", "shared")
        }
        self._shared_stream = (aux_stream_dict or {}).get(AuxStreamType.MoeShared)
        # Fill target that ends the shared side stream where its last GEMM cannot release at exit (set at load)
        self._se_fence: Optional[torch.Tensor] = None
        # Captured steps of these rows launch the router projection ahead of the shared expert (set at load); 0: none
        self._router_first_rows = 0
        self.allreduce = engine_allreduce_create(
            self.mapping, model_config.allreduce_strategy, torch.bfloat16
        )

        self.attn_allreduce = (
            self.allreduce
            if attn_mapping is self.mapping
            else engine_allreduce_create(
                attn_mapping, model_config.allreduce_strategy, torch.bfloat16
            )
        )

    def post_load(
        self,
        lamport,
        attn_lamport,
        lamport_fc2: Optional[torch.Tensor] = None,
        dd_cluster16: bool = False,
        sm103: bool = False,
        tp16_ll_decode: bool = False,
        sm103_decode: bool = False,
        ll_decode: bool = False,
        *,
        single_request_generation: bool = False,
    ) -> None:
        """`lamport_fc2`: the model's Lamport FC2 buffer (`lowm_lamport_buffer`), or None. `sm103`: the GPU is SM103
        (`ModelingV2Core.sm103`). `tp16_ll_decode`: the low-latency decode of the TP16 layout on SM103
        (`ModelingV2Core.tp16_replicas` and `ll_decode`). `sm103_decode`: an SM103 generation server whose decode graphs
        run six rows (`ModelingV2Core.sm103`, `generation_role` and `six_rows`). `ll_decode`: the low-latency decode
        (`ModelingV2Core.ll_decode`). `single_request_generation`: a generation server of one request per step
        (`ModelingV2Core.single_request_generation`)."""
        self._router_first_rows = (
            _LL_ROWS if ll_decode and self.count_shared and self._shared_stream is not None else 0
        )
        if not self.count_shared and self.shared.piece is not None:
            self._zero_shared = torch.zeros(
                SHARED_LOWM_MAX_ROWS,
                self.dim,
                dtype=torch.bfloat16,
                device=self.moe.gate_bias.device,
            )
        self._shared_range = None
        # The split kernels are SM107's; SM103 keeps the whole decode piece.
        if (
            self.shared.piece is not None
            and self.mapping.tp_size == 2 * self.tp
            and get_sm_version() == 107
        ):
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
            self.engram is not None
            and get_sm_version() == 107
            and self.mapping.tp_size == 2 * self.tp
            and engram_gate_collapse_norm_takes(1, self.hc, self.dim)
        )
        if self._engram_entry:
            engram_gate_collapse_norm.prepare(self.moe.gate_bias.device)
        self.moe.post_load(sm103, tp16_ll_decode)
        if self.engram is not None:
            self.engram.sm103_ll = sm103 and single_request_generation
        self.attn.post_load(
            dd_cluster16,
            sm103,
            sm103_decode=sm103_decode,
            tp16_ll_decode=tp16_ll_decode,
            single_request_generation=single_request_generation,
            ll_decode=ll_decode,
        )
        if hc_boundary.supported(self.dim):
            # The single-pass boundary's fragments keep the stored FP32 mixer, which its kernel rounds itself.
            self.hc_attn_bw = hc_boundary.prepare_weight(self.hc_attn_fn, fp32=True)
            self.hc_ffn_bw = hc_boundary.prepare_weight(self.hc_ffn_fn, fp32=True)
            torch.cuda.current_stream().synchronize()
        # the split boundaries' one-shot all-reduce (`ModelingV2Core.post_load`)
        self.lamport = lamport
        self.attn_lamport = attn_lamport
        self.o_b_in_boundary = attn_lamport is not None
        # MoE-finalize boundaries of up to this many rows over the layer's fabric group (SM107, 8 or 16 ranks) run the
        # rsar kernel (`hc_allreduce_rsar`), fixed at load and compiled now; 0: the family op's kernel.
        self.rsar_rows = RSAR_MAX_ROWS if rsar_fits(lamport, self.dim, self.moe.topk) else 0
        if self.rsar_rows:
            for bf16_weights in (True, False):
                rsar_prime(lamport, self.moe.topk, bf16_weights)
        # Lamport FC2 rows only where rsar takes every row count the CuTe pair writes (its Lamport form compiles now)
        if lamport_fc2 is not None and self.rsar_rows >= self.moe.lowm_rows > 0:
            self.moe.lamport_fc2 = lamport_fc2
            self._se_fence = torch.zeros(1, dtype=torch.int32, device=lamport_fc2.device)
            rsar_prime(lamport, self.moe.topk, True, fc2_lamport=True)
        # Each TP rank has the same residual. Prepare the checkpoint's FP32 mixer weight and an arrival ticket per
        # boundary for the single-launch FMA mixer.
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
        """This rank's shared-expert partial: with `split` this replica's columns of the decode piece.
        `release_at_exit` (the decode piece or the split): the last launch releases its dependents only at its exit."""
        if split:
            return shared_expert_split(
                x, *self.shared.piece, self.shared.limit, *self._shared_range, release_at_exit
            )
        if release_at_exit:
            return self.shared(x, fp8, release_at_exit=True)
        return self.shared(x, fp8)

    def _shared_overlapped(self, x: torch.Tensor, fence: bool = False, split: bool = False):
        """-> (shared expert output, event to wait on or None); multi-stream steps run it on the side stream. `fence`:
        the side stream's last launch releases dependents only at completion; `split`: this replica's part."""
        fp8 = None
        # MV2-EXCEPTION(target): graph-captured vs eager is this step's input; inside a capture the FP8 copy runs only
        # once its kernel is compiled (`ready`), and the side stream runs only under a multi-stream (CUDA-graph)
        # forward (`do_multi_stream`): the engine's graph steps overlap the shared expert, its eager steps do not.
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
            # a launch with no early release: it starts once the shared expert has completed
            if fence and not at_exit:
                self._se_fence.zero_()
            done.record()
        return out, done

    def _ffn(
        self,
        x: torch.Tensor,
        all_rank_num_tokens,
        unfinalized: bool,
        xq=None,
        image: Optional[torch.Tensor] = None,
    ):
        """This rank's partial of the routed and shared experts, reduced by the next boundary. `unfinalized`: routed
        rows uncombined; with Lamport FC2 rows the boundary reads the shared row pre-wait."""
        n = x.shape[0]
        # The split's row counts: each replica runs its part of the decode piece and both parts enter the sum.
        split = self._shared_range is not None and x.shape[0] in SPLIT_ROWS
        skip_shared = not split and self._zero_shared is not None and shared_expert_lowm_serves(x)
        lamport = (
            unfinalized and self.moe.lamport_step(n) and (self.count_shared or skip_shared or split)
        )
        router_logits = None
        # MV2-EXCEPTION(target): graph-captured vs eager is this step's input: a captured step of the low-latency rows
        # launches the same router projection earlier, ahead of the shared expert's fork.
        if (
            n == self._router_first_rows
            and unfinalized
            and xq is not None
            and image is None
            and not skip_shared
            and shared_expert_lowm_serves(x)
            and do_multi_stream()
            and torch.cuda.is_current_stream_capturing()
        ):
            # The shared expert waits for the router through its fork; the router waits for the FFN-entry boundary.
            router_logits = dsv4_router_logits(x, self.moe.gate_weight)
            x.record_stream(self._shared_stream)
            logger.info_once(
                "SM103 captured the six-row router projection before the shared expert",
                key="v41_tep8_router_first",
            )
        if skip_shared:  # read only by the consumers below (the combine and the boundary kernels)
            shared, done = self._zero_shared[:n], None
        else:
            shared, done = self._shared_overlapped(x, fence=lamport, split=split)
        if unfinalized:
            fc2, scales, perm = self.moe.experts_unfinalized(x, xq, lamport, router_logits)
            routed = None
        else:
            routed = self.moe(x, all_rank_num_tokens, image)
        if done is not None:
            torch.cuda.current_stream().wait_event(done)
            if router_logits is not None:
                shared.record_stream(torch.cuda.current_stream())
        # Both replicas run the same tuning collectives. The MoE group sums one shared contribution.
        if not self.count_shared and not skip_shared and not split:
            shared.zero_()
        if unfinalized:
            return moe_unfinalized(shared, fc2, scales.view(n, -1), perm.view(n, -1), lamport)
        return torch.add(routed, shared)

    def _engram_entry_fused(self, n: int) -> bool:
        """Whether this Engram layer's split step of `n` rows runs its gate and the attention entry's collapse norm as
        one launch (`engram_gate_collapse_norm`)."""
        return self._engram_entry and engram_gate_collapse_norm_takes(n, self.hc, self.dim)

    def _split(self, n: int) -> bool:
        """Decode-sized rows under a multi-stream (CUDA-graph) forward: the boundary's critical half runs in one
        launch and its coefficients on the side stream, overlapping the sub-layer."""
        # MV2-EXCEPTION(target): graph-captured vs eager is this step's input (`do_multi_stream`): only the engine's
        # multi-stream graph steps split the boundary over the coefficient stream.
        return (
            self._coeff_stream is not None
            and do_multi_stream()
            and hc_split_enabled(n, self.dim, self.hc)
        )

    def _coefficients(self, which: str, residual: torch.Tensor, release_after_wait: bool = False):
        """The boundary's own (pre, post, comb) on the side stream -> (pre, post, comb, event to wait on). Up to 8 rows
        use a single FMA launch on the FP32 mixer. With release_after_wait, dependents can launch after
        the dependency wait. Larger batches use the mixer GEMM and bigfuse."""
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
        """One lagged boundary of the attention (`which = "attn"`) or FFN sub-layer.

        -> (residual with the previous post update applied, own pre, own post, own comb, normalized input).
        The single-pass kernel when this many rows are in its range (and compiled, under graph capture), DeepGEMM's
        one-kernel boundary from 1024 rows with a post update (`hc_mega_boundary`), else the post mapping and the
        two-launch pre-mapping. With `mxfp8` given (True or False) a sixth element: the
        normalized input in MXFP8 from the same launch when True and the single-pass kernel ran, else None (the
        attention then quantizes it itself). Last element: the event `comb` is pending on, or None. Under a multi-stream
        (CUDA-graph) forward the single-pass boundary leaves the Sinkhorn iterations of `comb` to the coefficient stream
        (the engine's deferred boundary), overlapping the sub-layer that follows; the next boundary waits for it."""
        norm = self.attn_norm if which == "attn" else self.ffn_norm
        fn, bw = getattr(self, f"hc_{which}_fn"), getattr(self, f"hc_{which}_bw")
        scale, base = getattr(self, f"hc_{which}_scale"), getattr(self, f"hc_{which}_base")
        n = residual.shape[0]
        args = (self.hc, self.sinkhorn, self.norm_eps, self.norm_eps, self.hc_eps, _HC_POST_MULT)
        with_post, mx = x_prev is not None, bool(mxfp8)
        # A multi-stream forward (graph warm-up included) defers Sinkhorn
        # and compiles only that variant, so it is checked first.
        # MV2-EXCEPTION(target): graph-captured vs eager is this step's input: the multi-stream (graph) forward defers
        # Sinkhorn, and inside a capture a boundary kernel runs only in a variant already compiled (`hc_boundary.
        # available`) or on a stream it already ran on outside tuning (`hc_mega_boundary.available`); their device
        # checks are the ops' own (sm_103 is routing's), the row ranges are this step's row count.
        defer = (
            bw is not None
            and self._coeff_stream is not None
            and do_multi_stream()
            and hc_boundary.available(
                n, self.dim, with_post, self.sinkhorn, deferred=True, mxfp8=mx, fp32=True
            )
        )
        if with_post and hc_mega_boundary.available(n, self.dim):
            # 1024+ rows: DeepGEMM's one-launch boundary, as stock's fused lagged boundary runs it past its single-pass
            # kernel's 1023 rows (`fused_hc_lagged` -> `mhc_fused_hc` -> `mega_mhc`), not the post mapping and the
            # two-launch pre-mapping. The same launch writes the q_a | kv GEMM's MXFP8 input (stock's `prequantized`).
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
        """The MoE-finalize boundary over the layer's group (`self.lamport`, the routed experts' group): the rsar
        kernel for an unfinalized MoE partial of up to `rsar_rows` rows, else the family op."""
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
        """Critical half of a split boundary -> (residual, normalized input). `partial`: `x_prev` still has to be
        summed over the group, which the kernel does in the same launch when the workspace is there. With `nvfp4_scale`
        (the FFN boundary ahead of the routed experts, as stock's) a third element: the normalized input's NVFP4 copy
        `(fp4, scales)` from the same launch, or None where that launch does not run."""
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
        """`rmsnorm(collapse(post_update(last FFN output)))` of the whole stream close in one launch (with the last
        all-reduce), or None where the split boundary does not apply."""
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
        """Bounded-replay boundary (the last unpooled KV owner, stock's `prepare_ced_global_kv`): publish the compressed
        KV and index-key rows of every row of the step from the resolved stream, normalized by the layer's own attention
        boundary, before the rows are narrowed to the final window."""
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
        image: Optional[torch.Tensor] = None,
    ) -> _HcState:
        """`st` -> the state after this layer (deferred when the next boundary can take the FFN's post update).
        `capture_rows`: in the decoder half of a bounded replay, the step rows the state's rows are (the draft's
        captures go to those rows)."""
        st.wait_coefficients()
        residual, pre_mix = st.residual, st.pre_mix
        split = self._split(residual.shape[0])
        lamport = self.lamport if split else None
        unfinalized = lamport is not None and image is None
        # the attention entry's (residual, normalized input) where the step's prologue or the Engram gate computes them
        entry = st.entry
        deferred = st.deferred
        if self.engram is not None:
            if deferred:  # the engram reads and rewrites the materialized stream
                if lamport is not None and st.allreduce is not None:
                    # all-reduce + post update in one launch (the collapse it also returns is not needed here)
                    residual = self._finalize_boundary(
                        st.x_prev, residual, st.post, st.comb, pre_mix, self.attn_norm
                    )[0]
                else:
                    residual = hc_post_mapping(st.reduced_x_prev(), residual, st.post, st.comb)
                deferred = False
            kv_shard = engram.kv.get(self.layer_idx)
            if (
                kv_shard is not None
                and split
                and image is None
                and self._engram_entry_fused(residual.shape[0])
            ):
                # gate and collapse norm in one launch; the stream is materialized, so the entry has no post update
                entry = self.engram.forward_precomputed_entry(
                    residual, kv_shard, engram.gather, self.engram.events[1], pre_mix, self.attn_norm,
                    self.norm_eps,
                )  # fmt: skip
            else:
                if (
                    kv_shard is not None
                ):  # looked up and projected ahead of this layer (`ModelingV2Core._run_layers`)
                    gated = self.engram.forward_precomputed(
                        residual, kv_shard, engram.gather, self.engram.events[1]
                    )
                else:
                    gated = self.engram(
                        residual,
                        engram.ids[:, self.engram.hash_index],
                        attn_metadata.all_rank_num_tokens,
                    )
                residual = gated if image is None else engram_image_rows(gated, residual, image)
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
            # The split FFN boundary reads these after its dependency wait: their launch releases it from its own wait.
            a_pre, a_post, a_comb, a_event = self._coefficients(
                "attn", residual, release_after_wait=True
            )
        else:
            x_prev = st.reduced_x_prev() if deferred else None
            # past the low-M kernel's rows the q_a | kv GEMM reads MXFP8: the
            # boundary writes that copy too (no separate quantize)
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
            # The draft reads the residual stream entering its target layers (the hc copies, flattened). As the engine's
            # layer does, it is captured on a side stream beside the attention (multi-stream forwards; else right here)
            # and joined before the FFN boundary.
            on_side = getattr(spec_metadata, "capture_on_side_stream", None)
            rows = {} if capture_rows is None else {"row_indices": capture_rows}
            if on_side is not None:
                capture_done = on_side(self.layer_idx, residual.flatten(1), **rows)
            else:
                spec_metadata.maybe_capture_hidden_states(
                    self.layer_idx, residual.flatten(1), **rows
                )
        # this rank's partial sum (in a split decode step of the low-M pair, its O-A latent for the FFN-entry boundary)
        x_attn = self.attn(h, ctx, None if split else h_mx, split and self.o_b_in_boundary)
        if capture_done is not None:
            torch.cuda.current_stream().wait_event(capture_done)
        f_event = None
        if split:
            torch.cuda.current_stream().wait_event(a_event)
            if self.attn_lamport is None:
                x_attn = engine_allreduce(self.attn_allreduce, x_attn)
            # the routed experts' NVFP4 rows come from the boundary's launch where the routing then only routes (stock)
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
            ):  # the attention boundary's comb is finished on the coefficient stream
                torch.cuda.current_stream().wait_event(a_event)
            residual, f_pre, f_post, f_comb, h, f_event = self._boundary(
                "ffn", x_attn, residual, a_post, a_comb, a_pre
            )
        x = self._ffn(
            h, attn_metadata.all_rank_num_tokens, unfinalized, xq if split else None, image
        )
        # Leave the partial sum and the post update to the next boundary (or the stream close).
        return _HcState(
            residual, f_pre, f_post, f_comb, x,
            self._reduce_unfinalized if unfinalized else self._reduce,
            f_event,
        )  # fmt: skip


def _step_positions(attn_metadata, position_ids, n: int) -> torch.Tensor:
    """The step's token positions `[n]` int32. A generation step (no context rows) reads the CSA2 metadata's live query
    positions (`csa2_positions`: prepared from the cached lengths, refreshed on the device by `on_update_kv_lens`, which
    the engine runs before the model), as stock's CSA2 layers do, so the cache rows and compressor state it writes are
    those stock writes; the engine's `position_ids` can differ from them (the warm-up's max-length dummy request carries
    position 0 at a cache length of max_seq_len - 1). A step with context rows, whose CSA2 prepare the metadata may
    leave to stock's first CSA2 layer, and metadata without CSA2 positions (unit tests) read `position_ids`."""
    live = getattr(attn_metadata, "csa2_positions", None)
    if isinstance(live, torch.Tensor) and getattr(attn_metadata, "num_contexts", 1) == 0:
        assert live.dtype == torch.int32 and live.numel() >= n, (
            "the CSA2 metadata's positions cover the step's rows"
        )
        return live[:n]
    return position_ids.reshape(-1).to(torch.int32).contiguous()


class ModelingV2Core(DecoderModel):
    # Whether the engine may capture a context step as a whole-body prefill CUDA graph (`prefill_cuda_graph_backend`):
    # never. Stock declines it under attention DP with a decoder replay plan (`DeepseekV41Model`); this target's
    # context path (`PrefillTarget`) runs eagerly in every layout and asserts it is not captured.
    supports_prefill_cuda_graph = False
    # The decode prologue's mark (`mark_prologue_start`): none until the engine marks a captured decode step.
    _prologue_pending = False
    _prologue_start: Optional[torch.cuda.Event] = None
    _prologue_event: Optional[torch.cuda.Event] = None
    _fork_refresh = False
    # TP16 on SM107: layer 0's split attention entry comes from the token ids in one launch (set at load)
    _embed_entry = False

    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        # CUDA-graph step rows: MXFP8 GEMM tactics tuned at warm-up
        graph_rows = csa2_mxfp8_graph_rows(model_config)
        csa2_mxfp8_gemm_tune_rows(graph_rows)
        cfg = model_config.pretrained_config
        self.cfg = cfg
        self.mapping = model_config.mapping
        self.attn_mapping = (
            self.mapping.split_tp_replicas(2, moe_tp_size=4, moe_ep_size=2)
            if self.mapping.tp_size == 16
            else self.mapping
        )
        # Facts of the deployment, fixed here and passed to the layers and ops that depend on them; per-step code
        # compares only the step's token count with what they fix.
        self.sm103 = get_sm_version() == 103
        # TP16: two TP8 attention replicas over MoE TP4 x EP4
        self.tp16_replicas = (
            self.attn_mapping is not self.mapping
            and self.mapping.tp_size == 16
            and self.mapping.moe_tp_size == self.mapping.moe_ep_size == 4
        )
        # every step holds one request, and the one decode CUDA graph is of batch 1
        graph_batches = tuple(model_config.cuda_graph_batch_sizes)
        self.single_request = model_config.max_batch_size == 1 and graph_batches == (1,)
        spec = model_config.spec_config
        # the embedded DSpark drafter proposes five tokens, verified by rejection sampling
        self.dspark_k5_rs = bool(
            spec is not None
            and spec.spec_dec_mode.is_dspark()
            and spec.draft_is_embedded_in_target
            and spec.max_draft_len == spec.block_size == 5
            and spec.use_rejection_sampling
        )
        self.generation_role = csa2_disagg_role() == "generation"
        # a generation server of one request per step; the engine passes it to the CSA2 cache manager it builds
        self.single_request_generation = self.generation_role and self.single_request
        model_config.extra_attrs["csa2_single_request_generation"] = self.single_request_generation
        self.six_rows = 6 in graph_rows
        # the low-latency generation server: one request of six verify rows per decode step on SM103
        self.ll_decode = (
            self.sm103
            and self.generation_role
            and self.single_request
            and self.dspark_k5_rs
            and self.six_rows
        )
        self.hc = cfg.hc_mult
        self.norm_eps = cfg.rms_norm_eps
        # The checkpoint directory (engram's tokenizer, the node-shared table key), as stock reads it: the path the
        # config was loaded from (`ModelConfig.from_pretrained` fills `_name_or_path` from its checkpoint dir; the
        # composite's travels on the text config, see `text_model_config`); `limits` declines a config without one.
        self.checkpoint_dir = checkpoint_dir(model_config)
        self.aux_stream_dict = {k: torch.cuda.Stream() for k in AuxStreamType}
        # The shared expert's stream runs at the decode graphs' priority, as stock's DeepseekV4ForCausalLM creates it
        # (the next boundary waits for its output); the other auxiliary streams stay at the default priority, as there
        self.aux_stream_dict[AuxStreamType.MoeShared] = torch.cuda.Stream(
            priority=decode_stream_priority(model_config.max_num_tokens)
        )
        self.aux_stream_dict["csa2_index_weights"] = (
            torch.cuda.Stream()
        )  # the engine's second CSA2 side stream
        # stock's `DeepseekV4Model.embed_tokens` (`use_masked_embedding_kernel=True`)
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
        # Engram look-back state (see `EngramHash.lookback`): a ring of compressed ids per request row (`hist`), the
        # step's request -> row map (`req_slot`) and which request owns which row, as stock owns them: a request keeps
        # its row until the engine releases it (`release_request_state`); the ring holds every request the rank can
        # (`EngramHistorySlots`, sized at the first step). Its last row is the dummy that padded (CUDA-graph) and
        # unknown requests write into.
        self.engram_slots: Optional[EngramHistorySlots] = None
        self._prev_reqs = 0
        self._prev_ids = None  # the request ids `on_step` last placed in `req_slot`, in row order
        self._recovery = None  # this step's Encoder recovery `(hist_end, floor)` per request (`csa2_encoder_recovery`)
        self._recovery_logged = False
        self._staging = {}  # pinned host staging of `on_step`'s uploads (`copy_host_to_device`)
        # A one-request generation server's host copy of the Engram token map (`post_load`): `on_step` writes a joining
        # request's row and look-back seeds by fills (`_fill_seeds`)
        self._host_token_map: Optional[np.ndarray] = None
        self._fwd_stream: Optional[torch.cuda.Stream] = (
            None  # the stream the forward runs on (set by the first forward)
        )
        self._step_inputs = (
            torch.cuda.Event()
        )  # the step's inputs (ids, positions) are ready: the Engram stream forks here
        # TP16 on SM107: multi-stream steps issue the second Engram layer at `_ENGRAM_SECOND_AT` (and mark it there)
        self._engram_defer = get_sm_version() == 107 and self.attn_mapping is not self.mapping
        self._engram_second = torch.cuda.Event()
        self.ll_gather = None  # see `post_load`
        # Multi-stream steps of these rows stagger the Engram projections (`_engram_staggered`, set at load); 0: none
        self._engram_stagger_rows = 0
        # A captured decode step's mark (`mark_prologue_start`, as the built-in DeepseekV41Model): the n-gram hash with
        # the Engram lookups, and the embedding with the stacked residual on `_prologue_stream`, wait only for it --
        # beside the engine's remaining input corrections. The model stream joins the prologue stream before layer 0:
        # it runs at the decode priority.
        self._prologue_stream = torch.cuda.Stream(
            priority=decode_stream_priority(model_config.max_num_tokens)
        )
        # A generation step's window and owner plans run on this stream from the step's start
        # (`attention.prefetch_step_plans`), at the decode priority.
        self._plans_stream = torch.cuda.Stream(
            priority=decode_stream_priority(model_config.max_num_tokens)
        )
        # TP16 on SM107: a captured decode step refreshes its positions on the plans stream and its spans on this one
        self._fork_refresh = get_sm_version() == 107 and self.attn_mapping is not self.mapping
        self._spans_stream = (
            torch.cuda.Stream(priority=decode_stream_priority(model_config.max_num_tokens))
            if self._fork_refresh
            else None
        )
        self._spans_ready = torch.cuda.Event()
        self._prologue_event = torch.cuda.Event()
        self._prologue_done = torch.cuda.Event()
        self._prologue_pending = False
        self._prologue_start: Optional[torch.cuda.Event] = None
        self._pre_mix0: Optional[torch.Tensor] = (
            None  # [_UNIFORM_ROWS, hc] fp32, column 0 ones: layer 0's `pre_mix`
        )
        # {rows per request L: (request row, (offset in the request, offset - L))} of up to `_UNIFORM_ROWS` rows
        self._uniform_rows = None
        self._prefill = PrefillTarget()
        self._decode = DecodeTarget()
        self.serves_images = False
        # Bounded decoder replay (stock's policy, `csa2_replay_policy`). The executor reads these names to decide
        # whether the cache manager's private decoder pages and the replay plan apply to this model.
        self.decoder_replay_split, self.decoder_replay_window = csa2_replay_policy(
            cfg, model_config, captures=True
        )
        self.ced_kv_precompute = self.decoder_replay_split is not None
        self.disagg_remote_tail_replay, self.disagg_context_only = csa2_remote_tail_policy(
            model_config, self.decoder_replay_split
        )
        assert not self.disagg_context_only, (
            "context-only decoder weight skipping is the dep2 target's"
        )
        self.encoder_replay_enabled = csa2_encoder_replay_enabled(
            model_config.max_num_tokens, self.decoder_replay_window, self.ced_kv_precompute
        )

    def _configure_mhc_boundaries(self, lamport, attn_lamport) -> None:
        """At load, before any capture: an SM103 generation server whose decode graphs run six rows takes the six-row
        MoE-finalize (rsar) and deferred O-B (obar) boundary kernels on the fabric workspace of its TP8 group; in TP16,
        the low-latency decode takes them on the 16 ranks of the experts and the 8 of each attention replica. The
        low-latency decode's MoE boundary also loads its residual and routes before its wait behind a CuTe FC2; in
        TP16 each replica's O-B boundary also reads its peers before it clears the retired slot."""
        if not (self.sm103 and self.generation_role and self.six_rows):
            return
        if lamport is attn_lamport:
            if lamport.mnnvl and lamport.nranks == 8:
                lamport.enable_sm103_six_rows(early_routes=self.ll_decode)
        elif (
            self.tp16_replicas
            and self.ll_decode
            and lamport is not None
            and lamport.mnnvl
            and attn_lamport.mnnvl
        ):
            lamport.enable_sm103_six_rows(early_routes=True)
            attn_lamport.enable_sm103_six_rows(ob_early_reads=True)

    def _configure_engram_stagger(self) -> int:
        """At load: the LL decode's steps project each Engram layer's whole WKV shard on the Engram stream, the second
        at `_ENGRAM_STAGGER_AT` (`_engram_staggered`) -> their rows, else 0."""
        layers = [layer for layer in self.layers if layer.engram is not None]
        if not (
            self.ll_decode
            and len(layers) == 2
            and layers[1].layer_idx > _ENGRAM_STAGGER_AT
            and all(
                layer.engram.precomputes(_LL_ROWS, self.ll_gather) and layer.engram.whole_fits()
                for layer in layers
            )
        ):
            return 0
        for layer in layers:
            layer.engram.prepare_whole()
        return _LL_ROWS

    def serve_images(self) -> None:
        """Called by the image model (`DeepseekV41ImageModel`) before the weights load: allocate `gate_bias_vl`."""
        self.serves_images = True
        for layer in self.layers:
            layer.moe.gate_bias_vl = nn.Parameter(
                torch.empty_like(layer.moe.gate_bias), requires_grad=False
            )

    # ---- weights: see weights.py ---------------------------------------------------
    def load(self, weights: dict) -> None:
        _weights.load(self, weights)

    def post_load(self) -> None:
        # The Lamport workspace of the TP group (one-shot all-reduce inside the boundary kernels): looked up now, not
        # during a CUDA-graph capture; collective over the group.
        lamport = hc_lamport_workspace(self.mapping, self.model_config.allreduce_strategy)
        # The peer-memory all-gather of the Engram shards at decode sizes; collective.
        self.ll_gather = ll_allgather_workspace(self.attn_mapping)
        attn_lamport = (
            lamport
            if self.attn_mapping is self.mapping
            else hc_lamport_workspace(self.attn_mapping, self.model_config.allreduce_strategy)
        )
        ready = attn_lamport is not None and self.ll_gather is not None
        dd_cluster16 = False
        if self.attn_mapping is not self.mapping:
            from tensorrt_llm._torch.distributed.communicator import Distributed

            # Both replicas must enter the next MoE collective or decline the target together.
            ready = all(Distributed.get(self.mapping).tp_allgather(ready, small_payload=True))
            # 16-CTA clusters only if every rank can place one, so both replicas compute the same bits
            fits = csa2_direct_decode_cluster16_fits(self.layers[0].attn.wq_a.device)
            dd_cluster16 = all(Distributed.get(self.mapping).tp_allgather(fits, small_payload=True))
        if not ready:
            # MV2-EXCEPTION(routing): whether the TP group has peer memory (IPC inside a node, MNNVL across the trays of
            # GB300 NVL72) is known only when the group sets its buffers up collectively, here at load (routing runs
            # without the GPUs and does not probe them; `limits.tep8_refused` declines the all-reduce strategies that
            # never get the workspace), so it is declined at load; auto still falls back to V1
            raise NoTarget(
                "at least one attention group has no peer memory "
                f"(attention Lamport workspace {'missing' if attn_lamport is None else 'set up'}, Engram all-gather "
                f"{'missing' if self.ll_gather is None else 'set up'}; the split boundaries and the Engram gathers run "
                "on IPC or MNNVL peer memory)"
            )
        self._configure_mhc_boundaries(lamport, attn_lamport)
        moe = self.layers[0].moe
        dim = self.layers[0].dim
        # One Lamport FC2 buffer for all layers (they run one at a time), made before any capture where rsar polls it
        lamport_fc2 = (
            lowm_lamport_buffer(moe.topk, moe.held, dim, moe.gate_bias.device)
            if moe.lowm_rows and rsar_fits(lamport, dim, moe.topk)
            else None
        )
        for layer in self.layers:
            layer.post_load(
                lamport,
                attn_lamport,
                lamport_fc2,
                dd_cluster16,
                self.sm103,
                self.tp16_replicas and self.ll_decode,
                self.sm103 and self.generation_role and self.six_rows,
                self.ll_decode,
                single_request_generation=self.single_request_generation,
            )
            if layer.engram is not None:
                layer.engram.table.post_load_weights()  # an importer of a node-shared table waits for its owner
        self._engram_stagger_rows = self._configure_engram_stagger()
        logger.info(
            f"modeling_v2 deepseek_v41 tep8 decode experts: rank {self.mapping.rank}, "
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
        logger.info(
            f"modeling_v2 deepseek_v41 tep8 mHC coefficients: rank {self.mapping.rank}, "
            + (
                "the mixer GEMM and bigfuse at every row count"
                if self.layers[0]._fma is None
                else "1..8 rows in one launch on the FP32 mixer weight"
            )
        )
        self.engram_hash = EngramHash(self.cfg, self.checkpoint_dir, torch.device("cuda"))
        if self.sm103 and self.single_request_generation:
            self._host_token_map = self.engram_hash.token_map.cpu().numpy()
        dev = torch.device("cuda")
        c = self.cfg
        rs = c.rope_scaling
        n_pos = c.max_position_embeddings
        # the engine's [positions, rope dims] fp32 layout only (`csa2_stock_rope_table`): the (cos, sin) pair tables
        # are converted once and not kept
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
        for layer in self.layers:
            layer.attn.prime_index_query_pack(self.rope[1])
        self.engram_slots = EngramHistorySlots(_RING, self.engram_hash.pad_id, _MAX_REQS, dev)
        self._prev_ids = None  # a fresh buffer: the next `on_step` writes every row
        iota = torch.arange(_UNIFORM_ROWS, device=dev)
        offsets = {L: (iota % L).to(torch.int32) for L in range(1, _UNIFORM_MAX_L + 1)}
        self._uniform_rows = {L: (iota // L, torch.stack((o, o - L))) for L, o in offsets.items()}
        self._pre_mix0 = torch.zeros(_UNIFORM_ROWS, self.hc, dtype=torch.float32, device=dev)
        self._pre_mix0[:, 0] = 1.0  # read only: every boundary writes its `pre` to a new tensor
        table = self.embed_tokens.weight
        self._embed_entry = bool(
            get_sm_version() == 107
            and self.attn_mapping is not self.mapping
            and self.layers[0].engram is None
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
        """Engine hook (completion, cancellation): the request's look-back row is free for the next request. The next
        `on_step` re-places every row: a request released and rescheduled in the same position gets a fresh row and its
        look-back seeded, as a new request does."""
        if self.engram_slots is not None:
            self.engram_slots.release(request_id)
        self._prev_ids = None

    def on_step(self, scheduled_requests, kvm) -> None:
        """Engine hook, outside graph capture: give every request of the step a history slot.

        A request new to this engine is seeded with its `max_n - 1` committed tokens before the
        step's first position. That is exact: it has never run here, so nothing is in flight and
        the host list is complete. Later steps maintain the ring on the device themselves.
        """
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
                # only the look-back tokens, as the engine's `prepare_disagg_generation_request` reads them
                # (`get_tokens_range`): `get_tokens` marshals the request's whole history, O(prompt) per new request
                lo = max(0, p0 - look)
                toks = r.get_tokens_range(0, lo, p0) if p0 > lo else []
                for k, pos in enumerate(range(lo, p0)):
                    seed_slot.append(s)
                    seed_pos.append(pos % _RING)
                    seed_tok.append(int(toks[k]))
            slots.append(s)
        dev = self.hist.device
        n, k = max(len(slots), self._prev_reqs), len(seed_slot)
        if self._host_token_map is not None and n + k <= _FILL_SEEDS:
            self._fill_seeds(n, slots, seed_slot, seed_pos, seed_tok)
            self._prev_reqs = len(slots)
            return
        # One upload through reused pinned staging (the engine's `copy_host_to_device`, as its engram history seeds and
        # rows are uploaded), not a fresh pinned tensor per copy: the rows' slots, then a churn step's seeds (flat ring
        # index, token id).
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

    def _fill_seeds(self, n, slots, seed_slot, seed_pos, seed_tok) -> None:
        """`on_step`'s writes of the rows' slots and the seeds' compressed ids (mapped on the host) as fills of single
        entries, which take the values as kernel arguments."""
        dummy = self.engram_slots.dummy
        for row in range(n):
            self.req_slot[row : row + 1].fill_(slots[row] if row < len(slots) else dummy)
        for slot, pos, token in zip(seed_slot, seed_pos, seed_tok):
            self.hist[slot, pos : pos + 1].fill_(int(self._host_token_map[token]))

    # ---- forward -------------------------------------------------------------------
    def _select_target(self, step: "_Step", attn_metadata) -> "PrefillTarget | DecodeTarget":
        """Which target runs this step.

        A step of nothing but generation requests (no context rows) is the decode specialization, as
        the engine's backend serves every generation-only step: its indexer reads lengths on the
        device, so it can be captured in a CUDA graph, and an eager step whose requests carry
        different row counts (e.g. a draft-less first step after admission) stays on it too. Steps
        with context rows (chunks, a mixed batch) are the general case and take the exact span of
        each request (one host read per request)."""
        # A step on the engine's CUDA-graph metadata (a generation graph's warm-up runs and its capture) is decode at
        # any width: the general path is never captured, and the graph's warm-up must run the forward its capture
        # records.
        graph = bool(getattr(attn_metadata, "is_cuda_graph", False))
        decode = getattr(attn_metadata, "num_contexts", 1) == 0 and (
            step.n <= _PAGED_MAX_ROWS or graph
        )
        return self._decode if decode else self._prefill

    def mark_prologue_start(self, attn_metadata) -> None:
        """Engine hook (`DecoderRunner`), called behind a step's first input correction (the position correction):
        under the capture of a decode-only, attention-TP step, record where its Engram hash and lookups, embedding and
        stacked residual start (the built-in `DeepseekV41Model.mark_prologue_start`). They read only graph inputs (input
        ids, corrected position ids) and state the previous step left (the look-back ring, the request slots `on_step`
        wrote before the replay). Where `_fork_refresh` holds, the engine's position refresh that follows the mark runs
        on the plans stream."""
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
            if self._fork_refresh and fork is not None:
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
        # the done event of the step's position refresh where the engine ran it on the plans stream, or None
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
        if lora_params is not None:  # as the built-in model's attention: no LoRA
            raise NotImplementedError("the DeepSeek-V4.1 modeling_v2 targets do not implement LoRA")
        # Encoder recovery (stock's CED replay, as the dep2 / dep targets): with block reuse, a context request
        # whose Encoder pages were not kept recomputes its last Encoder rows before its chunk (`EncoderReplay`). Its
        # historical rows rebuild the Encoder working state only: they write no GLOBAL / INDEX rows (the replay's Global
        # claim holds them), and the request's Encoder SWA reads start at its recovery floor (`_step_ctx`). The plan is
        # consumed only after the forward succeeds, as stock's `DeepseekV41ForCausalLM.forward` does.
        requests = kwargs.get("context_requests")
        self._recovery = csa2_encoder_recovery(requests, len(attn_metadata.seq_lens))
        if self._recovery is not None and not self._recovery_logged and any(self._recovery[0]):
            self._recovery_logged = True
            hist = sum(csa2_encoder_replay_tokens(r) for r in requests)
            logger.info(
                f"DeepSeek-V4.1 tep8 Encoder recovery engaged: {hist} historical rows recomputed in this step"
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
        assert input_ids is not None, (
            "the raw token ids (the Engram hashes them), with or without image embeddings"
        )
        if inputs_embeds is not None:
            assert self.serves_images, "image embeddings require DeepseekV41ImageModel in front"
            kwargs["inputs_embeds"] = inputs_embeds
        # MV2-EXCEPTION(modelcore): the JIT compiles need the forward's device and stream outside any capture, which
        # the first (warm-up) forward is; each helper runs once per process and device and returns at once after.
        csa2_mxfp8_gemm_prewarm(
            input_ids.device
        )  # untuned-row GEMM kernels compile here (warm-up), not in a serving step
        # and every split-K form of the one-kernel HC boundary (DeepGEMM JIT, ~3.5 s each)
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
        # A marked step hashes from the corrected position ids at the mark, as the built-in hash provider does; the live
        # positions refreshed after it match on request rows, and padding rows hash into the dummy slot either way.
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
        self._step_inputs.record()  # ahead of the step's bookkeeping launches (the hash needs none of them)
        spans_ready = None
        if uniform:  # uniform (generation, CUDA graph): no host data baked in
            L = seq_lens[0]
            if const_rows:
                # load-time constants of the step's shape (views, no launch); both request spans in one subtraction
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
        """A uniform step's request spans `(cs, ce)` from its positions and in-request `offsets` `[2, n]`, and their
        done event: behind a position refresh on the plans stream (`live`) they run on the spans stream."""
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
        """Embedding, the 40 Hyper-Connection layers and the final norm; `ctx` fixes how the
        indexer reads its keys (exact span per request, or device-side lengths)."""
        n = step.n
        embeds, image = kwargs.get("inputs_embeds"), kwargs.get("image_mask")
        x, pre_mix, prologue_done, entry = self._prologue(step, input_ids, embeds)
        engram = _EngramStep(None, {}, self.ll_gather)
        projections = self._engram_launch(engram, step, input_ids, ctx)
        if engram.ids is None:  # the Engram layers look up in place: hashed here
            engram.ids = self._engram_hash(step, input_ids)
        if (
            prologue_done is not None
        ):  # join the prologue stream (the built-in `_PrologueFork.join`)
            cur = torch.cuda.current_stream()
            cur.wait_event(prologue_done)
            x.record_stream(cur)
            # The join's edges must land on a plain launch: a PDL kernel (layer 0's boundary) would make them
            # programmatic.
            x.new_zeros(1)
        spec_metadata = kwargs.get("spec_metadata")
        if hasattr(spec_metadata, "context_capture_lens"):
            spec_metadata.context_capture_lens = None
        requests = kwargs.get("context_requests")
        if not (
            self.encoder_replay_enabled
            or csa2_uses_private_decoder_cache(self, attn_metadata.kv_cache_manager)
        ):
            requests = None  # (stock's forward hands its planner no requests then)
        plan = csa2_step_replay_plan(
            self, attn_metadata, bool(kwargs.get("all_token_states_required", True)), requests
        )
        st = _HcState(x, pre_mix, entry=entry)
        rows = None  # the step rows the decoder half runs, when the replay compacts them
        saved_counts = attn_metadata.all_rank_num_tokens
        mode = csa2_remote_tail_mode(attn_metadata)
        a0 = self.layers[0].attn
        plans_ctx = ctx
        if prefetch_step_plans(
            ctx,
            a0.sources,
            a0.ratios,
            self._plans_stream,
            readers=(a0.side_stream, a0.weights_stream),
            spans_ready=step.spans_ready,
        ):
            _log_step_plans(n, step.spans_ready is not None)
        elif step.spans_ready is not None:
            # the layers read the refreshed positions and the spans on this stream
            torch.cuda.current_stream().wait_event(step.spans_ready)
        try:
            for i, layer in enumerate(self.layers):
                if mode is not None and i == self.decoder_replay_split:
                    if mode == SOURCE:
                        out = self._finish_source(layer, st, ctx)
                        break
                    st, ctx = self._enter_remote_tail(layer, st, ctx, attn_metadata)
                if plan is not None and i == self.decoder_replay_split:
                    st, ctx, rows = self._enter_decoder(layer, st, ctx, plan, attn_metadata)
                    if image is not None and rows is not None:
                        image = image.index_select(0, rows)
                    if (
                        rows is not None and rows.numel() == 0
                    ):  # no row of the step runs the decoder half (every rank holds the same rows: no peer to join)
                        out = x.new_zeros(n, x.shape[-1])  # (x: the embedded rows, `[n, hc, dim]`)
                        break
                for project in projections.get(i, ()):
                    project()
                st = layer(st, ctx, attn_metadata, engram, spec_metadata, rows, image)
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

    def _finish_source(self, layer, st: _HcState, ctx: StepCtx) -> torch.Tensor:
        """A remote-tail source at the replay boundary: publish GLOBAL KV and index keys, return collapsed stream."""
        x = self._resolve(st)
        if x.shape[0] == 0:
            return x.new_empty(0, x.shape[-1])
        collapsed = hc_collapse(x, st.pre_mix) if x.is_contiguous() else hc_pre(x, st.pre_mix)
        if not ctx.paged:
            layer.attn.publish_global(
                flashinfer_rmsnorm(collapsed, layer.attn_norm, layer.norm_eps), ctx
            )
        return collapsed

    def _enter_remote_tail(self, layer, st: _HcState, ctx: StepCtx, attn_metadata):
        """A remote-tail destination at the replay boundary: publish GLOBAL rows and apply per-request SWA floors."""
        x = self._resolve(st)
        layer.publish_global(x, st.pre_mix, ctx)
        floors = csa2_remote_tail_floors(
            list(attn_metadata.csa2_remote_tail_starts), int(attn_metadata.num_contexts), ctx.nreq
        )
        floors = maybe_pin_memory(floors).to(x.device, non_blocking=True)
        if ctx.floor is not None:
            floors = torch.maximum(ctx.floor, floors)
        return _HcState(x, st.pre_mix), dataclasses.replace(ctx, published=True, floor=floors)

    def _enter_decoder(self, layer, st: _HcState, ctx: StepCtx, plan, attn_metadata):
        """The bounded-replay boundary, stock's `_enter_bounded_replay`: the decoder row counts (under attention DP,
        every rank's); where the rows or window floors change, the stream is resolved, the owner layer's compressed rows
        of every row are published, only the plan's rows are kept (the last `window` rows of each prompt chunk, every
        generation row) and the plan's per-request SWA floors apply. -> (state, ctx, kept rows or None)"""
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
        if (
            not plan.replays_local_tokens
        ):  # every row is kept; the floors still hide window rows of earlier chunks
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

    def _prologue(
        self, step: "_Step", input_ids: torch.Tensor, embeds: Optional[torch.Tensor] = None
    ):
        """The step's embedding and stacked residual `[n, hc, d]`, layer 0's `pre_mix`, the done event the model stream
        joins before layer 0 (or None) and layer 0's split attention entry `(residual, input)` (or None)."""
        n = step.n
        pre_mix = self._pre_mix0[:n] if self._pre_mix0 is not None and n <= _UNIFORM_ROWS else None
        if pre_mix is None:
            pre_mix = torch.zeros(n, self.hc, dtype=torch.float32, device=input_ids.device)
            pre_mix[:, 0] = 1.0
        if (
            embeds is None
            and self._embed_entry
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
            _log_embed_entry(n)
            return x, pre_mix, None, (x, h)
        if embeds is not None or step.hash_positions is step.positions:
            h = token_embedding(self.embed_tokens, input_ids) if embeds is None else embeds
            return h.unsqueeze(1).repeat(1, self.hc, 1), pre_mix, None, None
        stream = self._prologue_stream
        stream.wait_event(self._prologue_start)
        with torch.cuda.stream(stream):
            h = token_embedding(self.embed_tokens, input_ids)
            x = h.unsqueeze(1).repeat(1, self.hc, 1)
            self._prologue_done.record()
        return x, pre_mix, self._prologue_done, None

    def _engram_hash(self, step: "_Step", input_ids: torch.Tensor) -> torch.Tensor:
        """-> the step's bucket-local hash ids `[n, engram layers, cols]` (and the look-back ring updated)."""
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

    def _engram_launch(
        self, engram: "_EngramStep", step: "_Step", input_ids: torch.Tensor, ctx: StepCtx
    ) -> dict:
        """Decode sizes, as the engine's decode graph: the n-gram hash and both Engram layers' table lookups run now on
        the Engram stream (the engine hashes ahead of the graph; here the hash leaves the main stream's chain to the
        embedding); each projection (gather the head shards, project this rank's WKV columns) is issued ahead of its
        layer (`_ENGRAM_PROJECT_AT`: both layers' at once, as the built-in sm_103 schedule) and fills `engram.kv`
        (layer -> `(tensor, gathered)`). -> {loop index: [issue the projections]}; empty where a
        step is too wide for the peer-memory gathers (the Engram layers then look up and project in place). Multi-stream
        steps of `_engram_stagger_rows` rows take `_engram_staggered` instead."""
        layers = [layer for layer in self.layers if layer.engram is not None]
        if not layers or not all(
            layer.engram.precomputes(step.n, engram.gather) for layer in layers
        ):
            return {}
        # MV2-EXCEPTION(target): graph-captured vs eager is this step's input (`do_multi_stream`): the engine's
        # multi-stream graph steps look the Engram rows up on their own stream, eager steps inline.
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
        ):  # the request rows are load-time constants: fork right after the step's inputs
            stream.wait_event(self._step_inputs)
        else:  # the request rows were uploaded since
            stream.wait_stream(torch.cuda.current_stream())
        for t in (input_ids, step.hash_positions, step.tok_req):
            t.record_stream(stream)
        with torch.cuda.stream(stream):
            engram.ids = self._engram_hash(step, input_ids)
            ids = [engram.ids[:, layer.engram.hash_index].contiguous() for layer in layers]
        if (
            self._engram_defer
            and multi
            and len(layers) == 2
            and layers[1].layer_idx > _ENGRAM_SECOND_AT
        ):
            return self._engram_deferred(engram, step, layers, ids, stream)
        looked = []
        for layer, layer_ids in zip(layers, ids):
            e = layer.engram
            looked.append(
                (layer.layer_idx, e, e.lookup_async(layer_ids, stream, e.events[0], ordered=True))
            )
        n = step.n
        if (
            multi
            and n == self._engram_stagger_rows
            and _engram_side_gather_takes(engram.gather, n, looked)
        ):
            return self._engram_staggered(engram, looked, stream, ctx)

        def project():
            # As the built-in sm_103 decode graph (`_precompute_engram_kv_pair`): one peer-memory gather of both
            # head-shard lookups on the model stream, both WKV projections on the Engram stream, then one gather of
            # both WKV shards on the Engram stream with its grid capped (it spins beside the model stream's
            # all-reduce boundaries, which need free SMs on every rank); where a pair does not fit one shard slot,
            # each layer gathers its own (its WKV shard on the model stream, at its layer).
            cur = torch.cuda.current_stream()
            embs = [emb for _, _, emb in looked]
            gather = engram.gather
            # Where both pairs fit one gather slot, the lookup gather also runs on the Engram stream behind the lookups,
            # in one order on every rank, so layer 0 on the model stream does not wait for them; same kernels.
            side = _engram_side_gather_takes(gather, n, looked)
            if side:
                _log_engram_side_gather(n)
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
        _log_engram_defer(step.n)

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
    def _engram_staggered(engram: "_EngramStep", looked, stream, ctx: StepCtx) -> dict:
        """Both lookups gathered on the Engram stream, then each layer's whole WKV shard projected and gathered there:
        the first before loop 0, the second at `_ENGRAM_STAGGER_AT`, forked right after layer
        `_ENGRAM_STAGGER_AFTER_LOGITS_OF`'s indexer full-logits launch, else behind the model stream's launches
        so far."""
        gather = engram.gather
        logits_done, forked = torch.cuda.Event(), False

        def after_logits() -> None:
            nonlocal forked
            logits_done.record()
            forked = True

        # The projection then overlaps that layer's top-k and sparse decode instead of its MoE boundary.
        ctx.cache[("after_logits", _ENGRAM_STAGGER_AFTER_LOGITS_OF)] = after_logits
        # One stream keeps the group's gathers in one order on every rank.
        with torch.cuda.stream(stream):
            heads = engram_ll_allgather_pair(
                gather, looked[0][2], looked[1][2], max_programs=ENGRAM_SIDE_MAX_PROGRAMS
            )
        if torch.cuda.is_current_stream_capturing():
            logger.info_once(
                "SM103 captured six-row Engram projections at layers "
                f"{_ENGRAM_PROJECT_AT} and {_ENGRAM_STAGGER_AT}",
                key="v41_engram_stagger",
            )

        def publish(index: int) -> None:
            idx, e, _ = looked[index]
            cur = torch.cuda.current_stream()
            if index and forked:
                stream.wait_event(logits_done)
                logger.info_once(
                    "SM103 captured the second Engram projection after layer "
                    f"{_ENGRAM_STAGGER_AFTER_LOGITS_OF}'s indexer full logits",
                    key="v41_engram_after_logits",
                )
            elif index:
                stream.wait_stream(cur)
            with torch.cuda.stream(stream):
                kv = engram_ll_allgather(
                    gather, e.project_whole(heads[index]), ENGRAM_SIDE_MAX_PROGRAMS
                )
                e.events[1].record()
            kv.record_stream(cur)
            engram.kv[idx] = (kv, True)

        return {_ENGRAM_PROJECT_AT: [lambda: publish(0)], _ENGRAM_STAGGER_AT: [lambda: publish(1)]}

    @staticmethod
    def _engram_side_project(engram: "_EngramStep", layer, emb: torch.Tensor, stream) -> None:
        """One Engram layer's head-shard gather, WKV projection and WKV gather on the Engram stream, the gathers under
        the side grid cap (they spin beside the model stream's all-reduce boundaries); fills `engram.kv`."""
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
        # a context step's Encoder recovery: per request its Global end and the floor of its SWA reads
        hist_end = floor = hist_rows = None
        if not paged and self._recovery is not None:
            hist_rows = tuple(int(v) for v in self._recovery[0])
            hist_end, floor = (
                maybe_pin_memory(torch.tensor(v, dtype=torch.int64)).to(
                    step.positions.device, non_blocking=True
                )
                for v in self._recovery
            )
        swa = engine_swa_tables(attn_metadata, self.cfg.num_hidden_layers)
        return StepCtx(
            pos=step.positions, rid=step.tok_req, cs=step.cs, ce=step.ce, segs=segs,
            kvm=KvPools(attn_metadata.kv_cache_manager, swa), rope=self.rope,
            nreq=step.nreq, paged=paged, uniform=step.uniform,
            rows=None if step.uniform or not paged else tuple(b - a for a, b in step.bounds),
            floor=floor, hist_end=hist_end, hist_rows=hist_rows,
        )  # fmt: skip


@dataclass
class _EngramStep:
    """The step's Engram inputs: `ids [n, engram layers, cols]` bucket-local hash ids, the WKV shards projected ahead
    of their layers (`kv`: layer index -> `[n, out / tp]`), and the peer-memory gather of the group (or None)."""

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
    const_rows: bool = (
        False  # `tok_req` is a view of load-time constants (no launch of this step produced it)
    )
    # [n] int32 positions the Engram hash reads: `positions`, or a marked step's corrected position ids
    hash_positions: Optional[torch.Tensor] = None
    # `cs` / `ce` are written beside the model stream behind the step's position refresh: their done event
    spans_ready: Optional[torch.cuda.Event] = None

    def __post_init__(self) -> None:
        if self.hash_positions is None:
            self.hash_positions = self.positions


def _context_spans(step: "_Step", attn_metadata) -> list:
    """One past each request's last position. A step of context requests only takes them from the host's cached lengths
    (its positions are the engine's `position_ids`, cached + offset; dep2's form), so no device read drains the stream
    before the layers. A step with generation rows reads its positions back: those come from the CSA2 metadata's live
    positions, which the engine corrects on the device (`on_update_kv_lens`), so the host's lengths can lag them."""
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
    """The general case: context rows (chunks), a mixed batch, or any step too wide for the paged indexer."""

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
    """Generation-only steps: lengths stay on the device (CUDA-graph safe), paged indexer kernel."""

    def forward(
        self, core: ModelingV2Core, step: _Step, attn_metadata, input_ids, **kwargs
    ) -> torch.Tensor:
        ctx = core._step_ctx(step, attn_metadata, segs=[], paged=True)
        return core._run_layers(step, ctx, attn_metadata, input_ids, **kwargs)


def _nonfinite_flags_any_rank(gather, flags: torch.Tensor) -> Optional[torch.Tensor]:
    """The worker's non-finite verify-row flags OR-ed over the TP group by the peer-memory all-gather, or None; it may
    run beside the worker's passes (the gather's other launches are Engram gathers joined before the head)."""
    words = flags.to(torch.int32).view(1, -1)
    if not ll_allgather_takes(gather, 1, words.shape[1], torch.int32):
        return None
    return engram_ll_allgather(gather, words).view(gather.nranks, -1).any(dim=0)


class _PeerLogits:
    """The LM head's vocabulary shards of a step's verify rows and of the draft block, gathered on the head's own
    peer-memory gather (its launches stay apart from the Engram gathers' on side streams); other shards return None
    (the all-gather)."""

    def __init__(self, gather, shapes: tuple[tuple[int, ...], ...]) -> None:
        self.gather, self.shapes = gather, shapes

    def __call__(self, shard: torch.Tensor) -> Optional[torch.Tensor]:
        if shard.shape not in self.shapes:
            return None
        rows = shard.reshape(-1, shard.shape[-1]).contiguous()
        if torch.cuda.is_current_stream_capturing():
            logger.info_once(
                f"DeepSeek-V4.1 tep8: captured the peer-memory LM head gather of {rows.shape[0]} rows",
                key=f"v41_tep8_peer_logits_{rows.shape[0]}",
            )
        return engram_ll_allgather(self.gather, rows).view(*shard.shape[:-1], -1)


def _configure_peer_logits(
    config: ModelConfig, head: nn.Module, replicas: bool
) -> Optional[_PeerLogits]:
    """At load, for the low-latency decode: the BF16 vocabulary-sharded head's gather of the verify rows' and the draft
    block's shards over the peer memory of its TP group (`replicas`: each TP16 attention replica's), or None. Collective
    over the target's TP group."""
    spec = config.spec_config
    if not (
        is_vocab_sharded_lm_head(head)
        and head.weight.dtype == torch.bfloat16
        and head.output_dtype in (None, torch.bfloat16)
    ):
        return None
    cols = head.out_features
    gather = ll_allgather_workspace(head.mapping)
    ready = ll_allgather_takes(gather, spec.tokens_per_gen_step, cols, torch.bfloat16)
    if replicas:
        from tensorrt_llm._torch.distributed.communicator import Distributed

        # Both replicas run the head on the same rows, so they take the gather together.
        ready = all(Distributed.get(config.mapping).tp_allgather(ready, small_payload=True))
    if not ready:
        return None
    peer = _PeerLogits(gather, ((spec.tokens_per_gen_step, cols), (1, spec.block_size, cols)))
    # Both shapes compile before any capture; every rank advances the same two epochs.
    for shape in peer.shapes:
        peer(head.weight.new_zeros(shape))
    torch.cuda.synchronize()
    logger.info("DeepSeek-V4.1 tep8: the LM head gathers its vocabulary shards over peer memory")
    return peer


class _VerifyRowFlags:
    """The TP16 low-latency decode's non-finite flag of a step's verify rows: one kernel on its own stream beside the
    head's projection (`verify_row_flag`), OR-ed over the 16 ranks by the head's six-row multicast gather
    (`Tp16LogitGather.enable_row_flags`). The speculative worker takes it as the step's request flag
    (`SpecWorkerBase.enable_carried_nonfinite_flags`) instead of checking the rows and all-gathering the flags."""

    def __init__(self, gather: Tp16LogitGather, rows_shape: tuple[int, int]) -> None:
        self.flag, self.any = gather.enable_row_flags()
        self.rows_shape = rows_shape
        self.stream = torch.cuda.Stream(device=self.flag.device)

    def stage(self, rows: torch.Tensor) -> None:
        """Flag the contiguous verify rows on this stream, after the current stream's work so far."""
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            verify_row_flag(rows, self.flag)

    def join(self) -> None:
        """The current stream waits for the flag before the gather publishes it."""
        torch.cuda.current_stream().wait_stream(self.stream)

    def __call__(
        self, hidden_states: torch.Tensor, attn_metadata, spec_metadata
    ) -> Optional[torch.Tensor]:
        """The step's int32 request flag where its verify rows were the head's input: a generation-only step whose six
        hidden states are verified in order. None otherwise: the worker checks the rows itself."""
        if (
            attn_metadata.num_contexts == 0
            and spec_metadata.skip_verify_row_gather
            and hidden_states.shape == self.rows_shape
            and hidden_states.dtype == torch.bfloat16
            and spec_metadata.gather_ids.shape[0] == self.rows_shape[0]
        ):
            return self.any
        return None


class _ReplicaLogits:
    """The TP16 low-latency head (`speculative/head16`): each rank projects its replica's half of its TP8 vocabulary
    shard, and the 16 halves are gathered in vocabulary order by the multicast logit gather where every rank took it,
    else by the 16-rank peer-memory gather. Other inputs return None (the replica's gather)."""

    def __init__(self, workspace, first: int, rows: int, shapes: tuple[tuple[int, ...], ...]):
        self.workspace, self.first, self.rows, self.shapes = workspace, first, rows, shapes
        self.multicast: Optional[Tp16LogitGather] = None
        # The verify rows' non-finite flag, carried by the multicast gather of the six-row shape
        self.row_flags: Optional[_VerifyRowFlags] = None

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
        if x.shape not in self.shapes or x.dtype != torch.bfloat16 or x.device != weight.device:
            return None
        x = x.contiguous()
        row_flags = self.row_flags if x.shape == self.shapes[0] else None
        if row_flags is not None:
            row_flags.stage(x)
        # The half reads the live parameter, so a refit's in-place update reaches it.
        shard = torch.nn.functional.linear(x, weight.narrow(0, self.first, self.rows))
        flat = shard.view(-1, self.rows)
        if self.multicast is None:
            logits = engram_ll_allgather(self.workspace, flat)
        else:
            if row_flags is not None:
                row_flags.join()
            logits = tp16_logit_gather(self.multicast, flat)
        if torch.cuda.is_current_stream_capturing():
            logger.info_once(
                f"DeepSeek-V4.1 tep8: captured the TP16 half-shard LM head of {flat.shape[0]} rows "
                f"({'multicast' if self.multicast is not None else 'peer-memory'} gather)",
                key=f"v41_tep8_replica_logits_{flat.shape[0]}",
            )
        return logits.view(*x.shape[:-1], -1)


def _configure_replica_logits(config: ModelConfig, head: nn.Module) -> Optional[_ReplicaLogits]:
    """At load, for the TP16 low-latency decode (after `_configure_peer_logits`): the half-shard head of every rank and
    its 16-rank gather, or None on every rank. Collective over the 16 ranks."""
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.distributed.ll_allgather import LowLatencyAllGather
    from tensorrt_llm._torch.speculative.head16 import (
        half_rows,
        peer_buffers16,
        replica_layout,
        replica_shape_ok,
    )

    from .kernels.tp16_logit_gather import VOCAB, WIDTH, prepare_tp16_logit_gather

    dist = Distributed.get(config.mapping)
    layout = replica_layout(head.mapping)
    # The half is a plain projection of the dense weight: no LoRA, no locality-domain shards.
    eligible = (
        layout is not None
        and replica_shape_ok(head.out_features, head.num_embeddings)
        and head.supports_context_logits_workspace
        and head.weight.is_contiguous()
    )
    if not all(dist.tp_allgather(eligible, small_payload=True)):
        return None
    replica, rank, world = layout
    first, rows = half_rows(head.out_features, replica)
    made = peer_buffers16(
        world, LowLatencyAllGather.buffer_bytes(world.tp_size, _REPLICA_SHARD_BYTES)
    )
    workspace = None
    if made is not None:
        peers, keepalive = made
        # Vocabulary shard s is the half of replica s % 2 at replica rank s // 2.
        ordered = [peers[s // 2 + (s % 2) * head.mapping.tp_size] for s in range(world.tp_size)]
        try:
            workspace = LowLatencyAllGather(
                2 * rank + replica,
                world.tp_size,
                ordered,
                _REPLICA_SHARD_BYTES,
                keepalive=keepalive,
            )
        except torch.cuda.OutOfMemoryError as exc:
            logger.warning(f"DeepSeek-V4.1 tep8: no TP16 half-shard LM head gather ({exc})")
    spec = config.spec_config
    ready = ll_allgather_takes(workspace, spec.tokens_per_gen_step, rows, torch.bfloat16)
    if not all(dist.tp_allgather(ready, small_payload=True)):
        logger.warning(
            "DeepSeek-V4.1 tep8: the TP16 half-shard LM head has no gather; keeping the replica's"
        )
        return None
    hidden = head.weight.shape[1]
    replica_logits = _ReplicaLogits(
        workspace, first, rows, ((spec.tokens_per_gen_step, hidden), (1, spec.block_size, hidden))
    )
    if rows == WIDTH and head.num_embeddings == VOCAB:
        replica_logits.multicast = prepare_tp16_logit_gather(config.mapping, workspace.rank)
    # Both shapes compile before any capture; every rank issues the same gathers.
    for shape in replica_logits.shapes:
        replica_logits(head.weight.new_zeros(shape), head.weight)
    torch.cuda.synchronize()
    logger.info(
        "DeepSeek-V4.1 tep8: the TP16 LM head projects half of each shard and gathers the halves over "
        + ("the multicast logit gather" if replica_logits.multicast is not None else "peer memory")
    )
    return replica_logits


def _tp_replicas(core) -> int:
    """The attention replicas of `core` (a `ModelingV2Core`, or None before it is built): its attention mapping's PP
    coordinate counts them when it is not the layer mapping itself (`Mapping.split_tp_replicas`)."""
    attn = getattr(core, "attn_mapping", None)
    if attn is None or attn is getattr(core, "mapping", None):
        return 1
    return attn.pp_size


def _configure_sampler_rows(spec_config, worker: nn.Module | None) -> None:
    """Turn on the DSpark worker's single-request sampler rows where the fused sampler samples every row."""
    if (
        isinstance(worker, DSv41DSparkWorker)
        and spec_config.advanced_sampling_mode.is_fused
        and not spec_config.enable_confidence_scheduling
    ):
        worker.enable_single_request_rows()


class ModelingV2DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2(
    SpecDecOneEngineForCausalLM[ModelingV2Core, PretrainedConfig]
):
    #: The step targets ``_select_target`` hands the steps to.
    step_targets = (PrefillTarget, DecodeTarget)
    #: The decode step's per-step copies (``device_copy``).
    copy_plan = DECODE_COPY_PLAN
    #: Fixed at construction from the core's load-time facts: the low-latency generation decode.
    _ll_decode: bool = False
    #: Fixed at construction from the core's load-time facts: the GPU is SM103.
    _sm103: bool = False
    #: The core's single_request_generation fact, fixed at construction.
    _single_request_generation: bool = False
    #: The core's tp16_replicas fact, fixed at construction.
    _tp16_replicas: bool = False
    #: The LM head's peer-memory gather, made at the first load; captured graphs keep using it.
    _peer_logits: Optional[_PeerLogits] = None
    #: The TP16 LM head's half-shard projection, made with the peer-memory gather.
    _replica_logits: Optional[_ReplicaLogits] = None

    @property
    def runtime_hooks(self) -> RuntimeHooks:
        """The built-in step-loop hooks with the latency-bound decode step's host hooks. On TP replicas the tuned
        tactics are merged across ranks: rank r and r + 8 hold the same shards and must capture the same kernels. The
        low-latency decode also drops the sampler tail's no-op launches, writes the one-hot draft-probability rows
        without a host sync, and stages the first decode step of a received request on the steady path (all bitwise
        the stock results). An SM103 generation server of one request per step writes the padding one-hot draft rows
        of a joining request by fills (`padding_onehot_fills`, the same rows). Where the TP16 head's gather carries
        the non-finite verify-row flag (set at load), the sampler keeps that flag in its store
        (`sampler_store_nonfinite_flags`)."""
        spec_config = getattr(self, "spec_config", None)
        hooks = dataclasses.replace(step_hooks(spec_config), **decode_host_hooks(spec_config))
        if self._ll_decode:
            hooks = dataclasses.replace(
                hooks,
                spec_tail_bookkeep=True,
                context_onehot_index_fill=True,
                steady_onehot_admission=True,
            )
        if self._sm103 and self._single_request_generation:
            hooks = dataclasses.replace(hooks, padding_onehot_fills=True)
        if self._replica_logits is not None and self._replica_logits.row_flags is not None:
            hooks = dataclasses.replace(hooks, sampler_store_nonfinite_flags=True)
        if _tp_replicas(getattr(self, "model", None)) > 1:
            hooks = dataclasses.replace(hooks, merge_tuned_tactics_across_ranks=True)
        return dataclasses.replace(hooks, disagg_gen_compact_votes=self._sm103)

    def __init__(self, model_config: ModelConfig):
        # what routing declines (`limits.tep8_refused`), for a construction routing did not see: `auto` then falls back
        refused = tep8_refused(model_config)
        if refused:
            raise NoTarget(f"the deepseek_v41 tep8 target does not implement: {'; '.join(refused)}")
        require_peer_memory(model_config)
        model_config = text_model_config(model_config)
        cfg = model_config.pretrained_config
        assert cfg is not None
        # The inherited shell builds the DSpark draft model and its worker from
        # `speculative_config`; the draft stages live in the same checkpoint (`mtp.*`).
        core = ModelingV2Core(model_config)
        super().__init__(
            core,
            model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
            shell_mapping=core.attn_mapping if core.attn_mapping is not core.mapping else None,
        )
        opt_into_small_m_gemm(self)
        self._ll_decode = core.ll_decode
        self._sm103 = core.sm103
        self._single_request_generation = core.single_request_generation
        self._tp16_replicas = core.tp16_replicas

    def forward(self, *args, return_context_logits: bool = False, **kwargs) -> torch.Tensor:
        """Tell the core whether anything downstream reads non-final rows (stock's `DeepseekV41ForCausalLM.forward`):
        context logits, or the explicit full-context demand of a DSpark gather. The engine's forward consumes
        `return_context_logits` itself, so the core gets it as `all_token_states_required`; a bounded replay is refused
        for such a step."""
        required = bool(return_context_logits)
        spec_metadata = kwargs.get("spec_metadata")
        if (
            isinstance(spec_metadata, DSparkSpecMetadata)
            and spec_metadata.gather_ids is not None
            and spec_metadata._requires_all_context_logits is not None
        ):
            required = spec_metadata._requires_all_context_logits
        kwargs["all_token_states_required"] = required
        refuse_image_step(kwargs.get("multimodal_params"), self.model.serves_images)
        return super().forward(*args, return_context_logits=return_context_logits, **kwargs)

    def validate_request(self, request) -> None:
        """Engine hook at admission: a context request with image input needs the image model in front."""
        refuse_image_request(request, self.model.serves_images)

    def prepare_adp_inputs(
        self, attn_metadata, *, all_token_states_required: bool, requests=None
    ) -> None:
        """Engine hook, before the attention-DP token-count exchange (or a breakable prefill graph's padding choice):
        fix which rows of each context chunk run the decoder half (stock's `prepare_adp_inputs`)."""
        attn_metadata.decoder_replay_plan = csa2_replay_plan(
            self.model, attn_metadata, all_token_states_required, requests
        )

    def release_request_state(self, request_id: int) -> None:
        """Engine hook (the executor's request release: completion, cancellation, a warm-up dummy), as stock's: the
        request's Engram look-back row is freed for the next request."""
        self.model.release_request_state(request_id)

    def prepare_request_inputs(
        self, scheduled_requests, attn_metadata, promoted_context_request_ids
    ) -> None:
        """Engine hook, called outside graph capture before the step's inputs are built."""
        # The engine may call this hook on another stream than the forward runs on. The page tables, slot map and
        # history ring are read by the forward (or a graph replay) of the previous step, so every device write
        # here goes on the forward's own stream: stream order keeps it after that step and before this one.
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
        # The worker checks over the replica's TP group, the group of this gather.
        if gather is not None and mapping is not None and mapping.tp_size == gather.nranks:
            worker.enable_nonfinite_flags_op(
                functools.partial(_nonfinite_flags_any_rank, gather), beside_passes=True
            )
        if self._ll_decode:
            _configure_sampler_rows(self.spec_config, self.spec_worker)
        if self._ll_decode and self._peer_logits is None:
            self._peer_logits = _configure_peer_logits(
                self.model_config, self.lm_head, self._tp16_replicas
            )
            self.lm_head.enable_logits_gather_op(self._peer_logits)
            if self._tp16_replicas and self._peer_logits is not None:
                self._replica_logits = _configure_replica_logits(self.model_config, self.lm_head)
                self.lm_head.enable_logits_projection_op(self._replica_logits)
            replica_logits = self._replica_logits
            if (
                replica_logits is not None
                and replica_logits.multicast is not None
                and worker is not None
            ):
                # Every rank of the 16 enables the flags between the same two gathers.
                replica_logits.row_flags = _VerifyRowFlags(
                    replica_logits.multicast, replica_logits.shapes[0]
                )
                worker.enable_carried_nonfinite_flags(replica_logits.row_flags)
                logger.info(
                    "DeepSeek-V4.1 tep8: the TP16 LM head's multicast gather carries the non-finite verify-row flag"
                )


class ModelingV2DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2Images(DeepseekV41ImageModel):
    """Image + text requests on the tep8 target: the family's image encoder in front of
    `ModelingV2DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2` (`vision/image_model.py`)."""

    TEXT_TARGET = ModelingV2DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2
