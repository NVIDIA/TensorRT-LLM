# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 attention of deepseek-v4.1-flash, assembled from catalog entries.

Semantics are the checkpoint reference's `Attention` / `Compressor` / `Indexer` (HF `model.py`); the state
lives in the engine's `CSA2CacheManager` pools (the allocator), in the row formats of `csa2_pack_rows`:

* SWA pool, per layer: the last 128 rotated, fp8-quantized `kv` rows;
* GLOBAL / INDEX pools, per KV-source layer: compressed `kv` rows (fp4) and index-key rows (fp4);
* COMPRESSOR pools, per ratio-2 source layer: the fp32 value / gate of the last two positions.

Every step is graph-safe: shapes are static, positions are device data, page tables are the manager's
device tables (rewritten before each replay).
"""

import collections
import contextlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import sm103_indexer_supported
from tensorrt_llm._torch.attention.backends.sparse.params import get_indexer_mqa_logits_elem_budget
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_bf16_lowm_proj import (
    csa2_bf16_lowm_proj,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_compressor import (
    csa2_owner_slots,
    owner_slot_descriptors,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_consumer_schedule import (
    csa2_consumer_schedule,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_candidates import (
    consumer_select_fused,
    prefetch_candidates,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_decode import (
    csa2_full_logits_capable,
    csa2_indexer_topk_decode,
    csa2_indexer_topk_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_descriptors import (
    csa2_indexer_descriptors,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_holes import (
    csa2_indexer_holes,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_packed import (
    csa2_indexer_plan,
    csa2_indexer_topk_packed,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (
    _lowm_fits,
    csa2_mxfp8_epilogue_rope,
    csa2_mxfp8_folds_norm_and_rope,
    csa2_mxfp8_linear,
    csa2_mxfp8_pack_n16_k64,
    csa2_mxfp8_packs_n16_k64,
    mxfp8_swizzled_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_o_projection import (
    csa2_o_a_lowm,
    csa2_o_a_mxfp8_scales,
    csa2_o_lowm_pair,
    csa2_o_projection,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_replay_compression import (
    csa2_replay_compress,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_sparse_decode import (
    csa2_direct_decode,
    csa2_direct_decode_sm107_forms,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_staged_context import (  # noqa: E501
    csa2_main_mapping,
    csa2_staged_context,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
    csa2_stock_rope_table,
    csa2_store_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_swa_slots import (
    csa2_swa_slots,
)
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm._utils import maybe_pin_memory

from ..fp8_weights import grouped_o_a_parameters
from ..limits import replica_deterministic_select
from ..ops.attention.csa2_index_query_pack import csa2_index_query_pack, csa2_index_query_pack_prime
from ..ops.attention.csa2_logits_schedule import csa2_logits_schedule
from ..ops.attention.csa2_q_norm import csa2_q_norm
from ..ops.residual.hc_lowm import hc_ob_deferrable, hc_ob_unprojected
from ..swa_tables import swa_table_static
from .ops.attention.csa2_qb_swa_store import csa2_qb_swa_store, csa2_qb_swa_store_capable

# `(role names)` of the manager's pools this module reads; spelled as in `CSA2CacheRole`.
SWA, GLOBAL, INDEX, COMP_KV, COMP_SCORE = (
    "SWA",
    "GLOBAL",
    "INDEX",
    "COMPRESSOR_KV",
    "COMPRESSOR_SCORE",
)

_WINDOW_ROWS = 128
_DIRECT_MAX_ROWS = 16  # rows the engine's direct decode serves in one launch
# rows of the SM103 direct decode forms: one request's token and its five drafts
_SM103_FORM_ROWS = 6
# rows of a decode step whose Reuse layers run their Q-B and SWA cache write as one launch
_QB_SWA_MAX_ROWS = 16
# decode steps of up to this many rows resolve their window slots one row per CTA (where the op has that form)
_SWA_ROW_CTA_ROWS = 16
_LOGGED = set()  # attention paths already reported (once per process, never on the hot path beyond one set lookup)


def _note(m, ctx, attn: str, store: str):
    role = (
        "swa"
        if not m.ratio
        else f"ratio{m.ratio}-"
        + (
            "cand-source"
            if m.is_cand_source
            else "index-owner"
            if m.is_owner
            else "cand-consumer"
            if m.uses_cands
            else "index-source"
            if m.is_index_source
            else "reuse"
        )
    )
    key = (role, m.hl, ctx.paged, attn, store)
    if key not in _LOGGED:
        _LOGGED.add(key)
        idx = (
            "-"
            if not (m.ratio and m.is_index_source)
            else (
                ("decode" if ctx.paged else "prefill-tiled" if m.uses_cands else "prefill-packed")
                + ("+candidates" if m.uses_cands or m.is_cand_source else "")
            )
        )
        from tensorrt_llm.logger import logger

        logger.info(
            f"V41 attention path: layer={role} heads={m.hl} step={'gen' if ctx.paged else 'ctx'} "
            f"store={store} attn={attn} indexer={idx}"
        )


@dataclass
class StepCtx:
    """Per-step data every layer shares (built once by the core's forward)."""

    pos: torch.Tensor  # [n] int32 absolute positions
    rid: torch.Tensor  # [n] int64 request row of each token
    cs: torch.Tensor  # [n] first position of the token's request in this step
    ce: torch.Tensor  # [n] one past its last position
    segs: List[Tuple[int, int, int, int]]  # (t0, t1, row, span) per request
    kvm: object  # the CSA2CacheManager
    rope: Dict[int, torch.Tensor]  # 0: base-theta table, 1: compressed-KV (YaRN) table
    nreq: int  # table rows (requests in the batch, padding included)
    topk: Optional[torch.Tensor] = None  # latest index source's picks
    cands: Optional[object] = (
        None  # candidate-source layer's block masks (per request list; one tensor if `paged`)
    )
    paged: bool = (
        False  # generation step: device-side lengths (CUDA-graph safe), paged indexer kernel
    )
    uniform: bool = False  # every request has the same number of consecutive rows (a decode step)
    rows: Optional[Tuple[int, ...]] = (
        None  # a generation step of mixed lengths (eager): each request's rows, host side
    )
    cache: dict = field(default_factory=dict)  # pool / table lookups made this step
    swa: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (
        None  # generation: (reads, writes, visible) of every layer
    )
    # the KV owner's compressed rows of this step are already in the pools (bounded-replay boundary)
    published: bool = False
    floor: Optional[torch.Tensor] = (
        None  # int64 [nreq] first window position each request's rows may read (bounded replay)
    )
    # [nreq] int64: an unconsumed Encoder replay's Global end per request (0 without one), context steps only. The
    # request's rows below it are historical: they rebuild the Encoder working state but publish no compressed rows
    hist_end: Optional[torch.Tensor] = None
    # `hist_end` on the host (one int per request row): the ratio-2 owners' compression batch is built without a sync
    hist_rows: Optional[Tuple[int, ...]] = None


def _unpublished_history(
    addr: torch.Tensor,
    first: torch.Tensor,
    cu_out: torch.Tensor,
    hist_end: torch.Tensor,
    ratio: int,
) -> torch.Tensor:
    """`addr` (an owner's GLOBAL write slot per compressed output) with -1 for the outputs an Encoder replay must not
    publish: request `r`'s outputs (`cu_out[r]:cu_out[r + 1]`) whose group `[first, first + ratio)` ends at or before
    its Global end `hist_end[r]`. Those rows are in the cache already (the replay's Global claim); stock's encoder
    replay compresses each owner from `hist_end - hist_end % ratio` on (`_prepare_owner_tables`), which is the same
    set of groups."""
    out = torch.arange(addr.shape[0], device=addr.device)
    req = torch.searchsorted(cu_out[1:].long(), out, right=True).clamp_max(hist_end.shape[0] - 1)
    return torch.where(first.long() + ratio > hist_end.long()[req], addr, -1)


def positions_read_behind_plans(rows: int) -> bool:
    """Whether a decode step of `rows` rows reads its positions only behind layer 0's join of the step plans: up to the
    direct decode's rows the query is rotated in the decode, never by a Q-B on a side stream forked before that join."""
    return rows <= _DIRECT_MAX_ROWS


def _swa_plan(ctx: StepCtx, ratios) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generation steps: the window slots of every layer, resolved once per step in one launch
    (`reads [layers, n, 128]` rows each query attends, `writes [layers, n]` its own row, `visible [layers, n]`)."""
    if ctx.swa is None:
        tables = ctx.kvm.swa_tables
        desc, ratio_t, floors = swa_table_static(tables, ratios)
        ctx.swa = csa2_swa_slots(
            ctx.pos, ctx.rid, tables, desc, ratio_t, floors[: ctx.nreq], _WINDOW_ROWS, _WINDOW_ROWS,
            _SWA_ROW_CTA_ROWS,
        )  # fmt: skip
    return ctx.swa


def _swa_context_slots(ctx: StepCtx, layer: int, ratios) -> Tuple[torch.Tensor, torch.Tensor]:
    """Context chunks attended as stock does (`csa2_staged_context`): the window rows every query reads `[n, 128]` and
    the pool row each query row is published at `[n]` in `layer`
    (stock's `csa2_swa_indices` / `csa2_swa_write_slots`)."""
    tables = ctx.kvm.swa_tables
    desc, ratio_t, floors = swa_table_static(tables, ratios)
    sl = slice(layer, layer + 1)
    floors = (
        floors[: ctx.nreq] if ctx.floor is None else ctx.floor
    )  # (the bounded replay's floors from its boundary on)
    reads, writes, _ = csa2_swa_slots(
        ctx.pos, ctx.rid, tables[sl], desc[sl], ratio_t[sl], floors, _WINDOW_ROWS, _WINDOW_ROWS
    )
    return reads[0], writes[0]


def _rows_per_request(ctx: StepCtx) -> int:
    """Generation steps: the rows every request has (a token and its drafts); 1 where they differ or not decode."""
    n = ctx.pos.shape[0]
    return n // ctx.nreq if ctx.paged and ctx.uniform and ctx.nreq and n % ctx.nreq == 0 else 1


# The owners' group buffers of generation steps and their descriptors live on the engine's cache manager
# (`_OWNER_PLAN` names the attribute), so they are released with it: the KV-cache estimation pass's manager, its page
# tables and the buffers built for it are not kept past its replacement. A uniform step (what the CUDA graphs capture)
# keeps its buffers per step shape, at the addresses its graph reads (bounded by the batch sizes times the rows per
# request); eager steps of mixed lengths reuse at most `_MIXED_PLANS` shapes, the least recently used first out.
def prefetch_step_plans(
    ctx: "StepCtx",
    sources,
    ratios,
    stream: Optional[torch.cuda.Stream],
    readers=(),
    spans_ready: Optional[torch.cuda.Event] = None,
) -> bool:
    """Issue the step's window and owner plans on `stream` (layer 0 joins the first, the first owner the second);
    `spans_ready`: `stream` already follows the position refresh. False where it does not apply (nothing issued)."""
    if not (ctx.paged and stream is not None and do_multi_stream()):
        return False
    if ctx.swa is not None or "owners" in ctx.cache:
        return False
    cur = torch.cuda.current_stream()
    fork, window_done, done = torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event()
    if spans_ready is None:
        fork.record(cur)
    with torch.cuda.stream(stream):
        if spans_ready is None:
            stream.wait_event(fork)
        _swa_plan(ctx, ratios)
        window_done.record(stream)
        if spans_ready is not None:
            stream.wait_event(spans_ready)
        _owner_plan(ctx, sources, ratios)
        done.record(stream)
    for t in ctx.swa:
        for r in readers:
            if r is not None and isinstance(t, torch.Tensor):
                t.record_stream(r)
    ctx.cache["plans_ready"] = window_done
    ctx.cache["owners_ready"] = done
    return True


def _join_step_plans(ctx: "StepCtx") -> None:
    """The first reader of the step's window plan on this stream joins its stream (once per step)."""
    done = ctx.cache.pop("plans_ready", None)
    if done is not None:
        cur = torch.cuda.current_stream()
        cur.wait_event(done)
        for t in ctx.swa or ():
            if isinstance(t, torch.Tensor):
                t.record_stream(cur)


def join_owner_plan(ctx: "StepCtx") -> None:
    """The first reader of the step's owner plan on this stream joins the plans' stream (once per step; its owner
    buffers persist across steps). The step's end joins it too, for a step whose layers read no owner plan."""
    done = ctx.cache.pop("owners_ready", None)
    if done is not None:
        torch.cuda.current_stream().wait_event(done)


_OWNER_PLAN = "_modeling_v2_v41_owner_plans"
_MIXED_PLANS = 8


def _owner_plans(ctx: StepCtx) -> Tuple[dict, "collections.OrderedDict"]:
    """(uniform-step plans, mixed-length plans) of the step's engine cache manager."""
    kvm = getattr(ctx.kvm, "kvm", ctx.kvm)
    plans = getattr(kvm, _OWNER_PLAN, None)
    if plans is None:
        plans = ({}, collections.OrderedDict())
        setattr(kvm, _OWNER_PLAN, plans)
    return plans


def _owner_plan(ctx: StepCtx, sources, ratios) -> dict:
    """Every KV owner's compressed groups of the step (GLOBAL write slots, first positions and, at ratio 2, the
    compression batch), once per step in one launch, as the engine's metadata resolves them (`_resolve_owner_slots`)
    before the layers run. Generation steps keep their buffers per step shape; context chunks (any rows per request,
    `segs`) build them for the step."""
    plan = ctx.cache.get("owners")
    if plan is not None:
        return plan
    if not ctx.paged:
        plan = ctx.cache["owners"] = _context_owner_plan(ctx, sources, ratios)
        return plan
    n, nreq, rows = ctx.pos.shape[0], ctx.nreq, ctx.rows
    assert nreq and (rows is not None or n % nreq == 0), (
        "a generation step: every request has the same rows"
    )
    next_n, dev = (max(rows) if rows is not None else n // nreq), ctx.pos.device
    tables = [_table(ctx, o, GLOBAL) for o in sources]
    key = (
        dev.index,
        n,
        nreq,
        rows is None,
        tuple((t.data_ptr(), t.stride(0), t.shape[1]) for t in tables),
    )
    uniform_plans, mixed_plans = _owner_plans(ctx)
    plans = uniform_plans if rows is None else mixed_plans
    plan = plans.get(key)
    if plan is None:  # first use is an eager step (the engine warms up before capturing graphs)
        assert not torch.cuda.is_current_stream_capturing(), (
            "the owners' group buffers are built by an eager step"
        )
        i32 = dict(dtype=torch.int32, device=dev)
        owners = {}
        for o, t in zip(sources, tables):
            r = ratios[o]
            batch = (
                (torch.empty(nreq, **i32), torch.empty(nreq, **i32), torch.empty(nreq + 1, **i32))
                if r == 2
                else (None,) * 3
            )
            owners[o] = (
                t,
                torch.empty(n, dtype=torch.int64, device=dev),
                torch.empty(n, **i32),
                r,
                _WINDOW_ROWS // r,
                *batch,
            )
        lengths, base = torch.full((nreq,), next_n, **i32), torch.zeros(nreq, **i32)
        plan = plans[key] = dict(
            lengths=lengths,
            base=base,
            ends=torch.empty(nreq, **i32),
            cu_seq=torch.arange(0, n + 1, next_n, **i32)
            if rows is None
            else torch.empty(nreq + 1, **i32),
            owners=owners,
            desc=owner_slot_descriptors(lengths, base, list(owners.values())),
            max_outputs=-(-next_n // 2),
        )
    if (
        rows is not None
    ):  # an eager step of mixed lengths: this step's rows per request (the engine's per-request lengths)
        assert not torch.cuda.is_current_stream_capturing(), (
            "a generation step of mixed lengths runs eagerly"
        )
        mixed_plans.move_to_end(key)
        while (
            len(mixed_plans) > _MIXED_PLANS
        ):  # (an evicted plan's last use is on this stream, before this step)
            mixed_plans.popitem(last=False)
        host = maybe_pin_memory(torch.tensor([0, *rows], dtype=torch.int32))
        host[1:] = host[1:].cumsum(0)
        plan["cu_seq"].copy_(host, non_blocking=True)
        plan["lengths"].copy_(host[1:] - host[:-1], non_blocking=True)
        plan["max_outputs"] = -(-next_n // 2)
        plan["ends"].copy_(ctx.ce.index_select(0, plan["cu_seq"][:-1].long()))
    else:
        plan["ends"].copy_(ctx.ce.view(nreq, next_n)[:, 0])
    csa2_owner_slots(
        plan["ends"], plan["lengths"], plan["base"], list(plan["owners"].values()), plan["desc"]
    )
    ctx.cache["owners"] = plan
    return plan


def _context_owner_plan(ctx: StepCtx, sources, ratios) -> dict:
    """`_owner_plan` of a context chunk: request `r` (`segs[r]`) has `t1 - t0` rows ending at position `span`, as the
    engine's prepare uploads its query lengths and KV ends; its compression batch has as many output rows as the step
    has rows (the engine's `capacity`). (The dep target's form.)"""
    n, dev = ctx.pos.shape[0], ctx.pos.device
    nreq = len(ctx.segs)
    i32 = dict(dtype=torch.int32, device=dev)
    rows = [t1 - t0 for t0, t1, _, _ in ctx.segs]
    assert [r for _, _, r, _ in ctx.segs] == list(range(nreq)) and sum(rows) == n, (
        "requests in table order, every row"
    )
    cu = [0]
    for r in rows:
        cu.append(cu[-1] + r)
    # the lengths, ends and cumulative rows in one pinned, asynchronous upload (no pageable copy in the forward)
    host = maybe_pin_memory(
        torch.tensor([*rows, *(span for _, _, _, span in ctx.segs), *cu], dtype=torch.int32)
    )
    packed = host.to(dev, non_blocking=True)
    lengths, ends, cu_seq = packed[:nreq], packed[nreq : 2 * nreq], packed[2 * nreq :]
    base = torch.zeros(nreq, **i32)
    owners = {}
    for o in sources:
        r = ratios[o]
        batch = (
            (torch.empty(nreq, **i32), torch.empty(nreq, **i32), torch.empty(nreq + 1, **i32))
            if r == 2
            else (None,) * 3
        )
        owners[o] = (
            _table(ctx, o, GLOBAL),
            torch.empty(n, dtype=torch.int64, device=dev),
            torch.empty(n, **i32),
            r,
            _WINDOW_ROWS // r,
            *batch,
        )
    plan = dict(
        lengths=lengths,
        base=base,
        ends=ends,
        cu_seq=cu_seq,
        owners=owners,
        desc=owner_slot_descriptors(lengths, base, list(owners.values())),
        max_outputs=max(1, -(-max(rows) // 2)),
    )
    csa2_owner_slots(ends, lengths, base, list(owners.values()), plan["desc"])
    return plan


def _per_rows(ctx: StepCtx, key, make):
    """A value made once per context step (keyed by the step's `pos`
    tensor: the bounded replay's boundary replaces it)."""
    hit = ctx.cache.get(key)
    if hit is None or hit[0] is not ctx.pos:
        hit = ctx.cache[key] = (ctx.pos, make())
    return hit[1]


def _chunk_visible(ctx: StepCtx, ratio: int) -> torch.Tensor:
    """Context chunks: compressed rows each row sees at `ratio` (int64 `[n]`), once per step and ratio (stock's
    `csa2_visible_lengths`, which its staging mapping and its context indexer read)."""
    return _per_rows(
        ctx, ("vis", ratio), lambda: torch.div(ctx.pos.long() + 1, ratio, rounding_mode="floor")
    )


_TILE_ELEMS_CAP = 1 << 28  # fp32 logits elements of one context-chunk indexer tile (1 GiB), as dep2


def _prefill_tile(width: int, budget: int) -> int:
    """Rows per indexer tile of a candidate consumer's context chunk (dep2's): as many as the engine's MQA-logits budget
    (`budget`: fp32 elements of one `[rows, width]` logits tile, `_Attention.logits_budget`, capped at 1 GiB of
    logits) allows, and never fewer than 1024."""
    return max(1024, min(budget, _TILE_ELEMS_CAP) // max(1, width))


def _table(ctx: StepCtx, layer: int, role: str) -> torch.Tensor:
    key = ("t", layer, role)
    if key not in ctx.cache:
        ctx.cache[key] = ctx.kvm.step_table(layer, role, ctx.nreq)
    return ctx.cache[key]


def _pool(ctx: StepCtx, layer: int, role: str) -> torch.Tensor:
    key = ("p", layer, role)
    if key not in ctx.cache:
        ctx.cache[key] = ctx.kvm.pool(layer, role)
    return ctx.cache[key]


class _Attention(nn.Module):
    # The engine's `enable_heuristic_topk` (`sparse_attention_config`): wide selections run the hint-free self-sampling
    # GVR top-k when set, the exact radix top-k otherwise (exact either way, up to ties). Set by the layer from the
    # deployment's config.
    heuristic_topk: bool = True
    # The engine's context selection (`CSA2Indexer` prefill top-k): the self-sampling GVR top-k, which is exact,
    # whenever `use_self_sampling_topk` holds, whatever `enable_heuristic_topk` says (that flag selects the decode
    # engine only).
    # Set by the layer from the deployment's config.
    prefill_self_sampling: bool = True

    def __init__(self, cfg, layer_idx: int, mapping):
        super().__init__()
        self.layer = layer_idx
        self.eps = cfg.rms_norm_eps
        self.dim, self.hd, self.rd = cfg.hidden_size, cfg.head_dim, cfg.qk_rope_head_dim
        self.n_heads, self.q_rank = cfg.num_attention_heads, cfg.q_lora_rank
        self.o_rank, self.o_groups = cfg.o_lora_rank, cfg.o_groups
        self.window = cfg.sliding_window
        self.ratio = cfg.compress_ratios[layer_idx]
        self.ratios = list(cfg.compress_ratios)
        srcs = sorted(cfg.kv_source_layer_ids)
        self.sources = srcs
        self.owner = max((s for s in srcs if s <= layer_idx), default=None) if self.ratio else None
        self.is_owner = layer_idx in srcs
        # The layer before the first owner (past layer 0) joins a generation step's owner plan on the model stream
        # (`_forward_fused`), so the owners' launches find it final; None: the first owner's compression joins it.
        self._owner_join = srcs[0] - 1 if srcs and srcs[0] >= 2 else None
        self.is_index_source = layer_idx in cfg.index_source_layer_ids
        # Whether a later Reuse layer of this index source's ratio reads its selections; a new owner or index source
        # ends them.
        self._has_image_reader = False
        if self.is_index_source and self.ratio:
            for i in range(layer_idx + 1, len(self.ratios)):
                if i in srcs or i in cfg.index_source_layer_ids:
                    break
                if self.ratios[i] == self.ratio:
                    self._has_image_reader = True
                    break
        cand = cfg.candidate_source_layer_id
        self.is_cand_source = layer_idx == cand
        self.uses_cands = 0 <= cand < layer_idx and self.is_index_source
        self.cand_block, self.cand_topk = cfg.candidate_block_size, cfg.candidate_topk_blocks
        self.index_topk, self.index_heads, self.index_hd = (
            cfg.index_topk,
            cfg.index_n_heads,
            cfg.index_head_dim,
        )
        # attention TP: heads and output groups split over the group; `forward` returns this rank's partial sum, which
        # the layer reduces with its own all-reduce
        self.tp, self.tp_rank = mapping.tp_size, mapping.tp_rank
        # One of the TP16 layout's two attention replicas: both must pick the same keys (deterministic top-k).
        self.deterministic_select = replica_deterministic_select(mapping)
        # The TP16 layout's one-request decode: the full-logits kernel loads the index pages L2 evict-first.
        self.full_logits_evict_first = self.deterministic_select
        # The engine's MQA-logits budget of the context indexer (`TLLM_INDEXER_MQA_LOGITS_ELEM_BUDGET`, the engine's
        # own variable that also sizes its logits workspace): read once here, as the engine reads it at load.
        self.logits_budget = get_indexer_mqa_logits_elem_budget()
        self.side_stream = None  # the layer's side stream for generation-step overlap (set by the layer), None: inline
        self._side_events = (torch.cuda.Event(), torch.cuda.Event())  # (fork, side work done)
        # an owner that is also an index source derives its index weights on this second side stream, next to its
        # compression chain (the engine's `weights_stream`); None: on the side stream after the compression
        self.weights_stream = None
        self._weights_done = torch.cuda.Event()
        self._q_events = (
            torch.cuda.Event(),
            torch.cuda.Event(),
        )  # (q_a | kv done, late query done)
        self._cand_event = (
            torch.cuda.Event()
        )  # candidate source: candidates and the consumers' schedule published
        self.hl = self.n_heads // self.tp
        self.gl = self.o_groups // self.tp
        self.scale = self.hd**-0.5

        def buf(*shape, dtype=torch.bfloat16):
            return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

        self.attn_sink = buf(self.hl, dtype=torch.float32)
        # the dense projections are the checkpoint's own MXFP8 weights:
        # E4M3 [N, K] with per-row 1x32 UE8M0 scales [N, K/32]
        fp8 = torch.float8_e4m3fn
        self.q_norm, self.kv_norm = buf(self.q_rank), buf(self.hd)
        self.wq_a, self.wq_a_s = (
            buf(self.q_rank, self.dim, dtype=fp8),
            buf(self.q_rank, self.dim // 32, dtype=torch.uint8),
        )
        self.wq_b, self.wq_b_s = (
            buf(self.hl * self.hd, self.q_rank, dtype=fp8),
            buf(self.hl * self.hd, self.q_rank // 32, dtype=torch.uint8),
        )
        self.wkv, self.wkv_s = (
            buf(self.hd, self.dim, dtype=fp8),
            buf(self.hd, self.dim // 32, dtype=torch.uint8),
        )
        self.w_qkv = None  # wq_a | wkv as one weight (and scale), built by `post_load`
        self.w_qkv_n16_k64: Optional[torch.Tensor] = (
            None  # its SM103 packed decode copy (`post_load`)
        )
        self._sm103_early_qkv = False
        od = self.n_heads * self.hd // self.o_groups
        # The checkpoint's E4M3 bytes and its 32x32 scales as per-row K32 codes, on SM103 and SM107 alike.
        self.wo_a, self.wo_a_scale = grouped_o_a_parameters(
            self.gl * self.o_rank, od, native_k32=True
        )
        self.wo_b, self.wo_b_s = (
            buf(self.dim, self.gl * self.o_rank, dtype=fp8),
            buf(self.dim, self.gl * self.o_rank // 32, dtype=torch.uint8),
        )
        if self.is_owner:
            self.c_norm = buf(self.hd)
            self.c_wkvg_bf16 = None  # value | gate weight at ratio 2 in bf16, built by `post_load`
            if self.ratio == 2:
                self.c_wkv, self.c_wgate = (
                    buf(self.hd, self.dim, dtype=torch.float32),
                    buf(self.hd, self.dim, dtype=torch.float32),
                )
            else:
                self.c_wkv = buf(self.hd, self.dim)
            self.i_wk, self.i_knorm = buf(self.index_hd, self.hd), buf(self.index_hd)
        if self.is_index_source:
            self.i_wq_b, self.i_wq_b_s = (
                buf(self.index_heads * self.index_hd, self.q_rank, dtype=fp8),
                buf(self.index_heads * self.index_hd, self.q_rank // 32, dtype=torch.uint8),
            )
            self.i_wproj = buf(self.index_heads, self.dim)

    def post_load(
        self,
        cluster16: bool = False,
        sm103: bool = False,
        sm103_decode: bool = False,
        tp16_ll_decode: bool = False,
        *,
        single_request_generation: bool = False,
        ll_decode: bool = False,
    ) -> None:
        """After the weights are loaded: the fused q_a | kv weight, the swizzled scales and the compressor's weights;
        `cluster16`: every rank of the group can place the direct decode's 16-CTA clusters; `sm103`: the GPU is SM103
        (`ModelingV2Core.sm103`); `sm103_decode`: an SM103 generation server whose decode graphs run six rows (its
        `sm103`, `generation_role` and `six_rows`); `tp16_ll_decode`: the low-latency decode of the TP16 layout (its
        `tp16_replicas` and `ll_decode`); `single_request_generation`: a generation server of one request per step
        (`ModelingV2Core.single_request_generation`); `ll_decode`: the low-latency decode
        (`ModelingV2Core.ll_decode`)."""
        self._prep_projections(self.wq_a.device)
        if self.is_owner and self.ratio == 2:
            self.c_wkvg_bf16 = torch.cat([self.c_wkv, self.c_wgate], 0).to(torch.bfloat16)
        # a decode step's Reuse layer runs its Q-B and SWA cache write as one launch where the device has it (SM107)
        self._qb_swa = csa2_qb_swa_store_capable(self.wq_a.device)
        # the direct decode's SM107 keys-as-M forms (8 heads per rank): an index source exports its decoded main rows to
        # its Reuse layers and decodes its query and window rows before its dependency wait; a load-time capability
        self._direct_decode_forms = csa2_direct_decode_sm107_forms(self.hl, self.wq_a.device)
        # TP16 decode: SM107 keys-as-M launches at a 0% carveout; 16-CTA clusters where every rank fits them (load)
        tp16_decode = bool(self._direct_decode_forms and self.deterministic_select)
        self._direct_decode_carveout = 0 if tp16_decode else None
        self._direct_decode_cluster16 = tp16_decode and cluster16
        # SM103's eight-head keys-as-M decode of a six-row step: an index source exports its decoded main rows for
        # the Reuse layers of its owner and ratio, and a candidate consumer under PDL decodes its final window rows
        # before its dependency wait (its query and selections follow the wait); fixed at load
        sm103_h8 = sm103 and self.hl == 8 and self.window == 128
        self._sm103_image = sm103_h8
        self._sm103_pre_swa = bool(
            sm103_h8
            and self.tp == 8
            and self.uses_cands
            and self.index_topk == 512
            and get_env_enable_pdl()
        )
        # SM103's six-row q_a | kv decode launch reads a copy of the weight in the low-M kernel's load order; in the
        # TP16 low-latency decode a layer that neither owns nor exports index keys also converts its first weight
        # chunks before its dependency wait; fixed at load
        packs = bool(
            sm103_decode
            and sm103_h8
            and self.tp == 8
            and (not self.deterministic_select or tp16_ll_decode)
            and csa2_mxfp8_packs_n16_k64(self.w_qkv, self.q_rank)
        )
        if packs:
            packed = csa2_mxfp8_pack_n16_k64(self.w_qkv)
            if self.w_qkv_n16_k64 is None:
                self.w_qkv_n16_k64 = packed
            else:
                self.w_qkv_n16_k64.copy_(packed)  # captured graphs read this buffer
        else:
            self.w_qkv_n16_k64 = None
        self._sm103_early_qkv = bool(
            packs
            and tp16_ll_decode
            and not self.is_index_source
            and not self.is_owner
            and self.ratio in (1, 2)
            and get_env_enable_pdl()
        )
        # SM103's six-row O-A of one group: the direct decode rotates the output's RoPE channels back, so the O-A reads
        # its input as is and, under PDL, converts its first weight chunks before its dependency wait; in the TP16
        # low-latency decode a layer that owns no index keys leaves that launch's registers to the compiler; fixed at
        # load
        self._sm103_rotate_oa = bool(
            sm103_decode
            and sm103_h8
            and self.tp == 8
            and (not self.deterministic_select or tp16_ll_decode)
            and not self.is_index_source
            and self.ratio in (1, 2)
            and self.index_topk == 512
            and self.rd == 64
            and tuple(self.o_a_w.shape) == (1, 1024, 4096)
            and self.o_a_sf.dtype == torch.uint8
        )
        self._sm103_early_oa = self._sm103_rotate_oa and get_env_enable_pdl()
        self._oa_default_occupancy = bool(
            self._sm103_early_oa and tp16_ll_decode and not self.is_owner
        )
        # SM103: an owner's index weights join this stream at its indexer, their one reader, not at its cache store
        self._weights_at_indexer = sm103
        # SM103's six-row decode kernel forms of a generation server of one request per step; fixed at load
        self._sm103_single_request = sm103 and single_request_generation
        # an index source's store may release the full-logits indexer early (`_store_releases_logits`), under PDL
        self._fl_early = bool(
            self.is_index_source
            and get_env_enable_pdl()
            and csa2_full_logits_capable(self.wq_a.device.index)
        )
        # TP16: the full-logits indexer skips the page mask of rows without a hole (owner's hole flags); load-time
        self._fl_holes = bool(
            self.full_logits_evict_first
            and self.is_index_source
            and not self.uses_cands
            and csa2_full_logits_capable(self.wq_a.device.index)
        )
        if self._fl_holes:
            csa2_indexer_holes.prepare(self.wq_a.device)
        # SM103's low-latency decode: an index source scores its six rows with the CSA2 full-logits kernel, released
        # early by its store under PDL, and selects with eight CTAs per row (`six_row_owner`); fixed at load
        self._sm103_full_logits = bool(
            ll_decode
            and sm103_h8
            and self.tp == 8
            and self.is_index_source
            and not self.uses_cands
            and self.index_heads == 32
            and self.index_topk == 512
            and self.heuristic_topk
            and (not self.deterministic_select or tp16_ll_decode)
            and get_env_enable_pdl()
        )
        # a candidate consumer's store may release its reindex select early (`_store_releases_reindex`), PDL on SM107
        self._reindex_early = bool(
            self.uses_cands
            and get_env_enable_pdl()
            and torch.cuda.get_device_capability(self.wq_a.device) == (10, 7)
        )
        # a candidate consumer's index Q-B packs its index queries itself (`_idxq_pack_applies`) on SM107
        self._idxq_pack = bool(
            self.uses_cands and torch.cuda.get_device_capability(self.wq_a.device) == (10, 7)
        )
        # SM107: the decode projections take the lowm_decode_sm107 parts at their rows (`sm107_ll`); fixed at load
        self._sm107_ll = torch.cuda.get_device_capability(self.wq_a.device) == (10, 7)
        # SM107: an index source's LL index Q-B folds the query latent's norm (`_idx_norm_folds`); fixed at load
        self._idx_fold = bool(self._sm107_ll and self.is_index_source and self.ratio)
        # The TP16 low-latency decode on SM103: a candidate consumer of ratio 1 packs its six rows' index queries in its
        # index Q-B as SM107's do (`_idxq_pack_applies`), on the CuTe low-M kernel; fixed at load
        self._sm103_idxq_pack = bool(
            self._sm103_pre_swa
            and tp16_ll_decode
            and not self.is_owner
            and self.ratio == 1
            and (self.index_heads, self.index_hd, self.q_rank, self.rd) == (32, 128, 1280, 64)
            and (self.cand_block, self.cand_topk) == (8, 2048)
            and tuple(self.i_wq_b.shape) == (4096, 1280)
            and self.i_wq_b.is_contiguous()
            and IS_CUTLASS_DSL_AVAILABLE
            and sm103_indexer_supported(self.i_wq_b.device)
        )

    # ---- helpers -----------------------------------------------------------------
    def _prep_projections(self, dev):
        """Fused q_a | kv weight and the swizzled scales the quantized GEMM reads (`post_load`)."""
        csa2_indexer_topk_decode.prepare_block_select(self.wq_a.device)
        self.w_qkv = torch.cat([self.wq_a, self.wkv], 0)
        self.w_qkv_s = torch.cat([self.wq_a_s, self.wkv_s], 0)
        self.wq_a.data, self.wkv.data = self.w_qkv[: self.q_rank], self.w_qkv[self.q_rank :]
        self.wq_a_s.data, self.wkv_s.data = self.w_qkv_s[: self.q_rank], self.w_qkv_s[self.q_rank :]
        self.sw = {
            k: mxfp8_swizzled_scales(v)
            for k, v in (("qkv", self.w_qkv_s), ("q_b", self.wq_b_s), ("o_b", self.wo_b_s))
        }
        if self.is_index_source:
            self.sw["i_q_b"] = mxfp8_swizzled_scales(self.i_wq_b_s)
        self.alpha = torch.ones(1, dtype=torch.float32, device=dev)
        od = self.wo_a.shape[1]
        self.o_a_w, self.o_a_sf = (
            self.wo_a.view(self.gl, self.o_rank, od),
            self.wo_a_scale.unflatten(0, (self.gl, -1)),
        )
        self.o_a_mx = csa2_o_a_mxfp8_scales(self.o_a_sf)

    def _index_desc(self, ctx):
        """The index owner's per-row paged descriptors, built once per step for all the layers that read its keys. Under
        attention TP (as the built-in `_deepgemm_page_mask`) the same launch also writes the DeepGEMM-masked table, with
        which the paged logits score unallocated pages -inf themselves (`ctx.cache[("masked", owner)]`)."""
        o = self.owner
        key = ("desc", o)
        if key not in ctx.cache:
            _, _, visible = _swa_plan(ctx, self.ratios)
            masked = self.tp > 1 and self.index_heads <= 32
            out = csa2_indexer_descriptors(
                _table(ctx, o, GLOBAL), ctx.rid, visible[o], self.ratio, masked=masked
            )
            ctx.cache[key] = out[:4]
            ctx.cache[("masked", o)] = out[4] if masked else None
        return ctx.cache[key]

    def _index_holes(self, ctx):
        """The index owner's per-row hole flags over its descriptors (`csa2_indexer_holes`), once per step."""
        key = ("holes", self.owner)
        if key not in ctx.cache:
            _, _, visible, valid = self._index_desc(ctx)
            ctx.cache[key] = csa2_indexer_holes(valid, visible)
        return ctx.cache[key]

    def _index_weights(self, x, bf16=False):
        # the engine's index weights: bf16 projection (low-M kernel at decode sizes), then `(proj * scale).float()` in
        # one launch; `bf16`: into bf16, as the engine's candidate consumers (their sparse logits kernel reads bf16
        # weights; on the side stream that projects them, not on this layer's chain to the indexer)
        return csa2_bf16_lowm_proj(
            x,
            self.i_wproj,
            self.index_hd**-0.5 * self.index_heads**-0.5,
            torch.bfloat16 if bf16 else torch.float32,
        )

    def _prefill_index_desc(self, ctx):
        """Context chunks: the index owner's GLOBAL table cut to the columns the step's spans reach (the engine's table
        is `max_seq_len / 128` columns wide, and every per-row page gather of the indexer is that wide) and the rows'
        descriptors over it (`csa2_indexer_descriptors`), once per owner and step (dep2's)."""
        o = self.owner

        def make():
            cols = -(
                -max(seg[3] for seg in ctx.segs) // _WINDOW_ROWS
            )  # a GLOBAL page holds 128 positions
            table = _table(ctx, o, GLOBAL)[:, :cols]
            return table, csa2_indexer_descriptors(
                table, ctx.rid, _chunk_visible(ctx, self.ratio), self.ratio
            )

        return _per_rows(ctx, ("pdesc", o), make)

    def _prefill_index_plan(self, ctx):
        """Context chunks: the index owner's packed indexer groups (`csa2_indexer_plan`, stock's per-step indexer plan:
        pieces bounded by the MQA-logits budget, merged up to 32768 rows) and a cache of their DeepGEMM schedules, once
        per owner and step (dep2's)."""
        o = self.owner
        return _per_rows(
            ctx,
            ("plan", o),
            lambda: (
                csa2_indexer_plan(
                    ctx.segs,
                    self.ratio,
                    ctx.kvm.kvm.max_seq_len // self.ratio,
                    self.logits_budget,
                    ctx.pos.device,
                ),
                {},
            ),
        )

    def _index_topk(
        self, ctx, x, q, pos, w=None, full_logits_required: bool = False, early_loads: bool = False
    ):
        """`q`: the store's quantized index queries; `full_logits_required`: the store released the indexer
        (`_store_releases_logits`); `early_loads`: the descriptors, hole flags and head weights precede that store."""
        o = self.owner
        if w is None:
            w = self._index_weights(x)
        if ctx.paged:
            desc = self._index_desc(ctx)
            sched = None
            if (
                self.uses_cands
            ):  # every consumer of the step scores the same candidates: one schedule per step
                ready = ctx.cache.pop("cands_ready", None)
                if (
                    ready is not None
                ):  # published (with the schedule) on the source layer's side stream
                    torch.cuda.current_stream().wait_event(ready)
                # Decode rows the one-launch select serves (the built-in Reindex consumers, `reindex_select_`)
                # need no paged sparse-logits schedule, as the built-in model builds none for them.
                if not consumer_select_fused(pos.shape[0], ctx.cands, self.index_topk):
                    key = ("csched", o)
                    if key not in ctx.cache:
                        ctx.cache[key] = csa2_consumer_schedule(
                            ctx.cands[2].reshape(-1), desc[0], ctx.cands[1]
                        )
                    sched = ctx.cache[key]
            # the candidate source publishes on a side stream (only later layers read the candidates), as the engine:
            # the second one (the engine publishes on `csa2_side_stream`, apart from the stream that projects the next
            # layers' queries), so a long publication does not hold the next layers' query projections back
            pub = self.weights_stream if self.weights_stream is not None else self.side_stream
            # MV2-EXCEPTION(target): graph-captured vs eager is this step's input (`do_multi_stream`): only the engine's
            # multi-stream graph steps publish the candidates on the side stream.
            side = pub if self.is_cand_source and pub is not None and do_multi_stream() else None
            idx, cands = csa2_indexer_topk_decode(
                q,
                w,
                pos,
                ctx.rid,
                _pool(ctx, o, INDEX),
                _table(ctx, o, GLOBAL),
                self.ratio,
                self.index_topk,
                ctx.kvm.kvm.max_seq_len // self.ratio,
                ctx.cands if self.uses_cands else None,
                (self.cand_block, self.cand_topk) if self.is_cand_source else None,
                desc,
                self.heuristic_topk
                and not (
                    self.is_cand_source and pos.shape[0] > 256
                ),  # as the engine: exact radix for wide sources
                cand_sched=sched,
                logits_sched=ctx.cache.get(("lsched", self.layer)),
                rows_per_request=_rows_per_request(ctx),
                publish_stream=side,
                publish_done=self._cand_event if side is not None else None,
                mask_unmapped=not self.uses_cands,  # as the engine: unallocated pages masked before the top-k
                cand_decode_topk=True,
                # the built-in attention-TP chain: the DeepGEMM-masked page table and a finalizing per-row cluster GVR
                tp_chain=self.tp > 1,
                masked_blocks=None if self.uses_cands else ctx.cache.get(("masked", o)),
                deterministic=self.deterministic_select,
                full_logits_required=full_logits_required,
                after_logits=ctx.cache.pop(("after_logits", self.layer), None),
                full_logits_early_loads=early_loads,
                full_logits_evict_first=self.full_logits_evict_first,
                full_logits_holes=(
                    self._index_holes(ctx) if self._full_logits_holes(ctx, pos.shape[0]) else None
                ),
                # a consumer's one-launch select may gather its candidate rows before its PDL wait: they are final once
                # this layer's store passed its own wait, which follows the source's index rows and publication
                reindex_pdl_hoist=self.uses_cands,
                reindex_warp_counts=self._sm103_single_request,
                short_owner_scan=self._sm103_single_request,
            )  # as the engine at decode: the multi-CTA block top-k of the candidates
            if side is not None:
                if not consumer_select_fused(pos.shape[0], cands, self.index_topk):
                    with torch.cuda.stream(
                        side
                    ):  # the consumers' schedule, after the publication on the same stream
                        ctx.cache[("csched", o)] = csa2_consumer_schedule(
                            cands[2].reshape(-1), desc[0], cands[1]
                        )
                        self._cand_event.record()
                    ctx.cache[("csched", o)].record_stream(torch.cuda.current_stream())
                # else the consumers' one-launch select reads the candidates alone: they wait on the publication
                # itself (`publish_done`, recorded by the indexer op behind it on that stream)
                ctx.cache["cands_ready"] = self._cand_event
        elif not self.uses_cands:
            # as stock's context indexer (`CSA2Indexer._run_packed_group`, dep2's): each request's prefix gathered once
            # per packed group (whole chunks up to the MQA-logits budget and 32768 rows, not 1024-row tiles), non-paged
            # MQA logits, the prefill top-k per row, and the candidate source's blocks from the same logits
            plan, scheds = self._prefill_index_plan(ctx)
            idx, cands = csa2_indexer_topk_packed(
                q,
                w,
                _chunk_visible(ctx, self.ratio),
                _pool(ctx, o, INDEX),
                _table(ctx, o, GLOBAL),
                self.ratio,
                self.index_topk,
                plan,
                ctx.kvm.kvm.max_seq_len // self.ratio,
                (self.cand_block, self.cand_topk) if self.is_cand_source else None,
                self.prefill_self_sampling,
                scheds,
                deterministic=self.deterministic_select,
            )
        else:
            # a candidate consumer (dep2's): the step's descriptors once per owner, tiles as wide as the logits budget
            span = -(-max(s[3] for s in ctx.segs) // self.ratio)
            width = -(-span // 8) * 8
            table, desc = self._prefill_index_desc(ctx)
            idx, cands = csa2_indexer_topk_prefill(
                q,
                w,
                pos,
                ctx.rid,
                _pool(ctx, o, INDEX),
                table,
                self.ratio,
                self.index_topk,
                width,
                ctx.cands,
                None,
                tile=_prefill_tile(width, self.logits_budget),
                desc=desc,
                heuristic=self.prefill_self_sampling,
                deterministic=self.deterministic_select,
            )
        if self.is_cand_source:
            ctx.cands = cands
        ctx.topk = idx

    # ---- forward -----------------------------------------------------------------
    def _main_image_step(self, n: int) -> bool:
        """Whether a decode step of `n` rows can share decoded main rows across layers: one launch of the SM107
        keys-as-M forms, or the SM103 six-row step."""
        if self._direct_decode_forms:
            return 0 < n <= _DIRECT_MAX_ROWS
        return self._sm103_image and n == _SM103_FORM_ROWS

    def _main_image_bytes(self, n: int, main_width: int, dev) -> int:
        """Bytes per row of an index source's main-row image (the engine's `main_rows_bytes`), 0 where it does not
        apply (`_main_image_step`; on SM103 also 512 selections and a Reuse layer that reads them)."""
        if not self._main_image_step(n):
            return 0
        if self._sm103_image and (main_width != 512 or not self._has_image_reader):
            return 0
        from tensorrt_llm._torch.attention.backends.sparse.csa2.direct_decode import main_rows_bytes

        return main_rows_bytes(self.hl, self.window, main_width, dev)

    def _full_logits_holes(self, ctx: StepCtx, n: int) -> bool:
        """Whether this index source's decode rows hand the CSA2 full-logits indexer the owner's hole flags: a
        one-request decode batch of at most eight rows, the batches that kernel scores."""
        return bool(
            ctx.paged
            and self._fl_holes
            and self.ratio
            and 0 < n <= 8
            and _rows_per_request(ctx) == n
        )

    def _store_releases_logits(self, ctx: StepCtx, n: int) -> bool:
        """Whether this index source's cache write releases its indexer early: only before the full-logits kernel of a
        one-request decode batch, which reads before its wait only rows written earlier. Timing only."""
        return bool(
            ctx.paged
            and (self._fl_early or (self._sm103_full_logits and n == _SM103_FORM_ROWS))
            and self.ratio
            and not self.uses_cands
            and 0 < n <= 8
            and _rows_per_request(ctx) == n
        )

    def _idxq_pack_applies(self, ctx: StepCtx, n: int) -> bool:
        """Whether this candidate consumer packs its index queries in its index Q-B (window rows on the side stream);
        its one-launch reindex select then follows the index Q-B directly. On SM103 (`_sm103_idxq_pack`) a one-request
        six-row decode step does."""
        if self._sm103_idxq_pack and not (
            n == _SM103_FORM_ROWS
            and ctx.nreq == 1
            and ctx.uniform
            and ctx.rows is None
            and not ctx.published
            and ctx.hist_end is None
        ):
            return False
        return bool(
            ctx.paged
            and (self._idxq_pack or self._sm103_idxq_pack)
            and self.ratio
            and 0 < n <= 64
            and ctx.cands is not None
            and consumer_select_fused(n, ctx.cands, self.index_topk)
            and self.i_wq_b.shape[0] % 128 == 0
            and _lowm_fits(n, self.i_wq_b.shape[0], self.i_wq_b.shape[1], self.i_wq_b)
        )

    def _positions_final(self, ctx: StepCtx) -> bool:
        """Whether a launch may read the step's positions and window slots before its dependency wait: a generation
        step past layer 0, whose keys-as-M decode releases its dependents only after its own wait (behind the plans)."""
        return bool(ctx.paged and self.layer > 0 and self._direct_decode_forms)

    def _owner_plans_final(self, ctx: StepCtx, owners_joined: bool) -> bool:
        """Whether an owner's compression and cache write may read the step's plans before their dependency wait: the
        owner plan was built before this layer and joined by an earlier one on this stream (`owners_joined`)."""
        return bool(self.is_owner and owners_joined and self._positions_final(ctx))

    def prime_index_query_pack(self, rope: torch.Tensor) -> None:
        """At load, before any capture: build this layer's SM103 six-row index Q-B packing (`_sm103_idxq_pack`) for the
        compressed-KV RoPE table `rope` the steps pass (`StepCtx.rope[1]`)."""
        if self._sm103_idxq_pack:
            csa2_index_query_pack_prime(_SM103_FORM_ROWS, self.i_wq_b, rope.shape[0])

    def _idx_norm_folds(self, n: int) -> bool:
        """Whether this index source's index Q-B of `n` rows folds the query latent's norm."""
        return self._idx_fold and csa2_mxfp8_folds_norm_and_rope(
            n, self.i_wq_b, self.index_hd, self._sm107_ll
        )

    def _store_releases_reindex(self, ctx: StepCtx, n: int) -> bool:
        """Whether this candidate consumer's cache write releases its reindex select early: the select reads the write's
        index queries only after its own wait, and what it gathers before that is already final. Timing only."""
        return bool(
            ctx.paged
            and self._reindex_early
            and self.ratio
            and 0 < n <= 8
            and ctx.cands is not None
            and consumer_select_fused(n, ctx.cands, self.index_topk)
        )

    def _main_image_in(self, ctx: StepCtx, n: int):
        """The image a Reuse layer copies its main rows from (its source's: same owner and ratio, same rows), or
        None."""
        if not (self.ratio and not self.is_index_source and self._main_image_step(n)):
            return None
        owner, ratio, image = ctx.cache.get("rows", (None, None, None))
        s_owner, s_ratio, slots = ctx.cache.get("slots", (None, None, None))
        if (
            image is None
            or slots is None
            or (owner, ratio) != (self.owner, self.ratio)
            or (s_owner, s_ratio) != (self.owner, self.ratio)
            or image.shape[0] != n
        ):
            return None
        return image

    def forward(
        self, x: torch.Tensor, ctx: StepCtx, x_mxfp8=None, o_b_in_boundary: bool = False
    ) -> torch.Tensor:
        """`x_mxfp8`: `x` already quantized by the mHC boundary. `o_b_in_boundary`: the next boundary takes the O-B
        projection, so a low-M pair decode-graph step returns the O-A latent (`ObUnprojected`) instead of the sum."""
        return self._forward_fused(x, ctx, x_mxfp8, o_b_in_boundary)

    def _compress(self, ctx, x, pos, plan_ready: bool = False):
        """Owner layers: this step's pooled latent rows (normalised, not rotated), their index-key projection, the flat
        GLOBAL pool row each is published at and the first position of its pair: the engine's compressor
        (`CSA2Compressor.project`: `csa2_compressor_project` over the bf16 projection) on the step's compressed groups
        (`_owner_plan`), for generation steps and context chunks alike (as the dep target). `plan_ready`: the step's
        plans were final before the compression's producers started (`_owner_plans_final`)."""
        L = self.layer
        plan = _owner_plan(ctx, self.sources, self.ratios)
        join_owner_plan(ctx)
        _, slots, first, _, _, starts, ends, cu_comp = plan["owners"][L]
        if self.ratio == 2:
            src = csa2_bf16_lowm_proj(
                x, self.c_wkvg_bf16
            )  # the engine's `bf16_projection` of `wkv_gate`
            state = (
                _pool(ctx, L, COMP_KV),
                _pool(ctx, L, COMP_SCORE),
                _table(ctx, L, COMP_KV),
                _table(ctx, L, COMP_SCORE),
            )
        else:
            src = csa2_bf16_lowm_proj(x, self.c_wkv)
            state, starts, ends, cu_comp = (None,) * 4, plan["ends"], plan["ends"], plan["cu_seq"]
        # (an Encoder-replay step's ratio-2 batch starts at each request's Global-end group: `csa2_replay_compress`)
        lat, k_raw = csa2_replay_compress(
            ctx,
            src,
            state,
            ends,
            starts,
            plan["cu_seq"],
            cu_comp,
            plan["max_outputs"],
            self.c_norm,
            self.eps,
            self.i_wk,
            self.ratio,
            plan_ready=plan_ready,
        )
        if ctx.hist_end is not None:  # an Encoder replay's historical groups publish nothing
            slots = _unpublished_history(slots, first, cu_comp, ctx.hist_end, self.ratio)
        return lat, k_raw, slots, first

    def publish_global(self, x: torch.Tensor, ctx: StepCtx) -> None:
        """Owner layer at the bounded-replay boundary (stock's `prepare_ced_global_kv`): publish the compressed KV and
        index-key rows of every row of `x` (the layer's normalised attention input) without running the layer; the layer
        then runs over the replay rows only, with `ctx.published` set."""
        assert self.ratio == 1 and self.is_owner and not ctx.paged, (
            "the replay boundary is an unpooled KV owner of a context step"
        )
        lat, k_raw, addr, first = self._compress(ctx, x, ctx.pos)
        rope_c = csa2_stock_rope_table(ctx.rope[1])
        main = (
            _pool(ctx, self.layer, GLOBAL).view(-1, 288),
            addr,
            lat,
            None,
            (first, rope_c, self.rd),
        )
        index = (
            _pool(ctx, self.layer, INDEX),
            addr,
            k_raw,
            (self.i_knorm, self.eps),
            (first, rope_c, self.rd),
        )
        csa2_store_rows(None, main, index, None)

    def _forward_fused(
        self, x: torch.Tensor, ctx: StepCtx, x_mxfp8=None, o_b_in_boundary: bool = False
    ) -> torch.Tensor:
        """Same math as `_forward_torch`; cache rows are quantized and published by one fused launch, ropes run in
        place, attention and the indexer use the engine's kernels, o_a is one grouped bmm."""
        L, pos, n, dev = self.layer, ctx.pos, x.shape[0], x.device
        rope_q = csa2_stock_rope_table(ctx.rope[1 if self.ratio else 0])
        rope_c = csa2_stock_rope_table(ctx.rope[1]) if self.ratio else None
        owners_joined = False
        if (
            ctx.paged
        ):  # the step's compressed groups of every owner, at the step's first layer on this stream
            # built before this layer, and joined by an earlier one where prefetched (its event left until a join)
            owners_joined = "owners" in ctx.cache and "owners_ready" not in ctx.cache
            _owner_plan(ctx, self.sources, self.ratios)
            if self.layer == self._owner_join and self._direct_decode_forms:
                join_owner_plan(ctx)  # ahead of this layer's decode (`_owner_plans_final`)
        plans_final = self._owner_plans_final(ctx, owners_joined)
        # Generation steps under a multi-stream (CUDA-graph) forward overlap the side work as the engine's CSA2 module
        # does: an index-source layer derives its index weights (and an owner its compressed rows) on the side stream
        # next to the query projections; any other layer projects its
        # query there while this stream publishes the window row.
        # MV2-EXCEPTION(target): graph-captured vs eager is this step's input (`do_multi_stream`): eager steps run the
        # side work inline.
        side = (
            self.side_stream
            if ctx.paged and self.side_stream is not None and do_multi_stream()
            else None
        )
        owns = bool(
            self.ratio and self.is_owner and not ctx.published
        )  # (the replay boundary published its rows)
        full = bool(self.ratio and (owns or self.is_index_source))
        side_w = comp = desc = lsched = wstream = holes = None
        if side is not None and full:
            fork, done = self._side_events
            with torch.cuda.stream(side):
                # descriptors, hole flags and logits schedule read only step metadata: issue them before the layer input
                desc = (
                    self._index_desc(ctx)
                    if self.is_index_source and ("desc", self.owner) not in ctx.cache
                    else None
                )
                # the full-logits kernel that a releasing store hands the indexer to reads no schedule
                if (
                    self.is_index_source
                    and not self.uses_cands
                    and not self._store_releases_logits(ctx, n)
                ):
                    lsched = csa2_logits_schedule(self._index_desc(ctx)[1], _rows_per_request(ctx))
                if self._full_logits_holes(ctx, n) and ("holes", self.owner) not in ctx.cache:
                    holes = self._index_holes(ctx)
                # A Reindex consumer of the one-launch select: its source's published candidate blocks' index rows go
                # to L2 while this layer projects (the built-in `prefetch_candidate_pages`, #22465), once published.
                ready = ctx.cache.get("cands_ready")
                if (
                    self.uses_cands
                    and ctx.cands is not None
                    and consumer_select_fused(x.shape[0], ctx.cands, self.index_topk)
                ):
                    if ready is not None:
                        side.wait_event(ready)
                    prefetch_candidates(
                        _pool(ctx, self.owner, INDEX), self._index_desc(ctx)[0], ctx.cands
                    )
                    for t in ctx.cands:
                        t.record_stream(side)
            fork.record()
            wstream = self.weights_stream if owns and self.is_index_source else None
            if (
                wstream is not None
            ):  # as the engine's FULL layers: the index weights next to the compression chain
                with torch.cuda.stream(wstream):
                    fork.wait()
                    x.record_stream(wstream)
                    side_w = self._index_weights(x)
                    self._weights_done.record()
            with torch.cuda.stream(side):
                fork.wait()
                # the owner's compressed rows first (the store waits for them), then the index weights (the top-k's)
                comp = self._compress(ctx, x, pos, plans_final) if owns else None
                if self.is_index_source and wstream is None:
                    side_w = self._index_weights(x, bf16=self.uses_cands)
                done.record()
            if lsched is not None:
                lsched.record_stream(torch.cuda.current_stream())
                ctx.cache[("lsched", self.layer)] = lsched
            if (
                desc is not None
            ):  # the owner's per-step paged descriptors were built there, off the critical path
                masked = ctx.cache.get(("masked", self.owner))
                for t in (*desc, masked):
                    if isinstance(t, torch.Tensor):
                        t.record_stream(torch.cuda.current_stream())
            if holes is not None:
                holes.record_stream(torch.cuda.current_stream())
        # q_a | kv in one projection; the q_norm is folded into q_b's input (and the index q_b's); the query RoPE is
        # applied by q_b's epilogue (small steps) or right after it, so every attention kernel reads a rotated query
        # outside decode graphs q_a | kv (and O-B below) run stock's native autotuned projection GEMM, as its CSA2
        # module's `native_mxfp8_gemm` (the same tuner calls in the same order at warm-up: the MoE tuner's dummy routing
        # then draws from the same RNG position as stock's)
        qr_raw, kv_raw = csa2_mxfp8_linear(
            x,
            self.w_qkv,
            self.w_qkv_s,
            self.sw["qkv"],
            self.alpha,
            self.q_rank,
            x_mxfp8=x_mxfp8,
            native_eager=True,
            sm107_ll=self._sm107_ll,
            sm103_ll=self._sm103_single_request,
            weight_n16_k64=self.w_qkv_n16_k64,
            early_qkv=self._sm103_early_qkv,
        )
        # generation steps run the engine's direct decode (single launch up to 16 rows, as its CSA2 module does; more
        # rows in chunks); it rotates the query as it loads it, unless q_b's
        # own epilogue already did (never with the folded q_norm)
        rope_in_decode = (
            ctx.paged
            and n <= _DIRECT_MAX_ROWS
            and not csa2_mxfp8_epilogue_rope(n, self.wq_b, rms_norm=True)
        )
        # a FULL layer whose Q-B takes the small-M kernel normalizes the latent once, as stock's `_project_query_latent`
        # (both Q-Bs read the normalized bf16 rows); other layers fold the norm into their Q-B kernel
        norm_once = full and csa2_mxfp8_epilogue_rope(n, self.wq_b)
        # MV2-EXCEPTION(target): multi-stream (graph) steps of the LL rows fold it into the index Q-B instead (its BF16
        # rounding moves to x * gamma) and normalize the late Q-B's input on the side stream; others keep `norm_once`
        idx_fold = norm_once and side is not None and self._idx_norm_folds(n)
        if idx_fold:
            q_in, q_norm = None, None
            idx_in, idx_norm = qr_raw, (self.q_norm, self.eps)
        elif norm_once:
            q_in, q_norm = csa2_q_norm(qr_raw, self.q_norm, self.eps), None
            idx_in, idx_norm = q_in, None
        else:
            q_in, q_norm = qr_raw, (self.q_norm, self.eps)
            idx_in, idx_norm = q_in, q_norm
        side_q = side is not None and not full
        # A Reuse layer of a graph-captured decode step of at most `_QB_SWA_MAX_ROWS` rows runs its Q-B and SWA cache
        # write as one launch on this stream (`csa2_qb_swa_store`) instead of the Q-B on the side stream.
        qb_swa = bool(
            self._qb_swa
            and side_q
            and ctx.paged
            and rope_in_decode
            and q_norm is not None
            and n <= _QB_SWA_MAX_ROWS
        )
        if qb_swa:
            side_q = False
            # the side stream still follows this stream here (the fork edge the side Q-B made): a later full layer
            # issues its descriptors / logits schedule on it ahead of its own fork, relying on that order
            fork, _ = self._side_events
            fork.record()
            side.wait_event(fork)
        # Index-source / owner layers project the attention query on the side stream after their compression (the
        # engine's late query of FULL layers: off this stream's chain to the indexer; the attention waits for it).
        late_q = side is not None and full
        # An index source's SM107 direct decode reads its query and window rows before its wait; a captured event join
        # is a programmatic edge, so the late Q-B launches with `release_at_exit` and the decode starts after it ends.
        ready_rows = bool(
            late_q
            and self.ratio
            and self.is_index_source
            and self._direct_decode_forms
            and 0 < n <= _DIRECT_MAX_ROWS
            and _lowm_fits(n, self.wq_b.shape[0], self.wq_b.shape[1], self.wq_b)
        )
        # A candidate consumer's index Q-B packs its index queries and its window-row cache write runs on the side
        # stream behind its late query (joined with it before the decode): a completed store then orders the query.
        idxq_pack = late_q and (idx_norm is None or idx_fold) and self._idxq_pack_applies(ctx, n)
        # SM103: a candidate consumer's six-row decode of one request decodes its window rows before its dependency
        # wait (`swa_ready`): the one-launch reindex select in front of it releases it only after its own wait, which
        # follows this layer's cache write. The late query joins by a programmatic edge: the decode reads it after
        # the wait.
        ready_swa_only = bool(
            late_q
            and self._sm103_pre_swa
            and not idxq_pack
            and n == _SM103_FORM_ROWS
            and ctx.nreq == 1
            and ctx.cands is not None
            and consumer_select_fused(n, ctx.cands, self.index_topk)
        )
        if side_q:
            fork, done = self._side_events
            fork.record()
        elif late_q:
            self._q_events[0].record()
        q = None  # (qb_swa: projected with the SWA write below)
        with torch.cuda.stream(side) if (side_q or late_q) else contextlib.nullcontext():
            if side_q:
                fork.wait()
            elif late_q:
                self._q_events[0].wait()
                if idx_fold:
                    qr_raw.record_stream(side)
                    q_in = csa2_q_norm(qr_raw, self.q_norm, self.eps)
                else:
                    q_in.record_stream(side)
            if not qb_swa:
                q = csa2_mxfp8_linear(
                    q_in,
                    self.wq_b,
                    self.wq_b_s,
                    self.sw["q_b"],
                    self.alpha,
                    0,
                    None if rope_in_decode else (pos, rope_q.view(-1, 2, self.rd // 2), self.hd),
                    q_norm,
                    release_at_exit=ready_rows and not idxq_pack,
                    sm107_ll=self._sm107_ll,
                    sm103_ll=self._sm103_single_request,
                ).view(n, self.hl, self.hd)
            if side_q:
                done.record()
            elif late_q and not idxq_pack:
                self._q_events[1].record()
        if side_q or late_q:
            q.record_stream(torch.cuda.current_stream())
        swa_pool = _pool(ctx, L, SWA).view(-1, 528)
        # a context chunk of a < 64-head rank attends as stock's backend does (E4M3 staging + trtllm-gen context FMHA):
        # its rows are published in the pool first and read back through the window slots, as there
        if ctx.paged:  # generation: attention reads the window straight from the pool
            _join_step_plans(ctx)  # (the plans built on their own stream, `prefetch_step_plans`)
            reads, writes, visible = _swa_plan(ctx, self.ratios)
            swa_slots = writes[L]
        else:
            ctx_reads, swa_slots = _swa_context_slots(ctx, L, self.ratios)
        swa = (swa_pool, swa_slots, kv_raw, (self.kv_norm, self.eps), (pos, rope_q, self.rd))
        main = index = index_q = packed_early = None
        if idxq_pack:
            # the index Q-B with its index-query packing (bit for bit the cache write's split job of its bf16 output)
            data, scales = csa2_index_query_pack(
                idx_in,
                self.i_wq_b,
                self.i_wq_b_s,
                self.sw["i_q_b"],
                pos,
                rope_c.view(-1, 2, self.rd // 2),
                sm107_ll=self._sm107_ll,
                rms_norm=idx_norm,
                rope_ready=self._positions_final(ctx),
            )
            packed_early = (data.view(n, self.index_heads, 64), scales.view(n, self.index_heads, 4))
            if self._sm103_idxq_pack and torch.cuda.is_current_stream_capturing():
                from tensorrt_llm.logger import logger

                logger.info_once(
                    "SM103 captured six-row Reindex query packing", key="sm103_reindex_pack"
                )
            with torch.cuda.stream(side):
                # this layer's window rows, behind its late query on the side stream (the decode joins both below)
                for t in (kv_raw, swa_slots):
                    t.record_stream(side)
                csa2_store_rows(swa, None, None, None)
                self._q_events[1].record()
        elif (
            self.ratio and self.is_index_source
        ):  # this stream's half, next to the side stream's (joined below)
            index_q = csa2_mxfp8_linear(
                idx_in,
                self.i_wq_b,
                self.i_wq_b_s,
                self.sw["i_q_b"],
                self.alpha,
                0,
                (pos, rope_c.view(-1, 2, self.rd // 2), self.index_hd),
                idx_norm,
                sm107_ll=self._sm107_ll,
                sm103_ll=self._sm103_single_request,
                rope_ready=self._positions_final(ctx),
            ).view(n, self.index_heads, self.index_hd)
        if side is not None and full:
            torch.cuda.current_stream().wait_event(self._side_events[1])
            if wstream is not None and not self._weights_at_indexer:
                torch.cuda.current_stream().wait_event(self._weights_done)
            for t in (side_w, *(comp or ())):
                if t is not None:
                    t.record_stream(torch.cuda.current_stream())
        if owns:
            lat, k_raw, addr, first = (
                comp if comp is not None else self._compress(ctx, x, pos, plans_final)
            )
            main = (_pool(ctx, L, GLOBAL).view(-1, 288), addr, lat, None, (first, rope_c, self.rd))
            index = (
                _pool(ctx, L, INDEX),
                addr,
                k_raw,
                (self.i_knorm, self.eps),
                (first, rope_c, self.rd),
            )
        # A Reuse layer of an index source that exported its decoded main rows copies them in; its cache write releases
        # the decode only after its own wait, so every earlier launch has completed when the decode starts.
        image_in = self._main_image_in(ctx, n) if ctx.paged else None
        # the store in front of the full-logits indexer releases it after its own wait (one decision for both)
        logits_early = self._store_releases_logits(ctx, n)
        if qb_swa:
            # the Q-B and this layer's SWA rows in one launch (a Reuse layer: no main / index rows, no index query)
            q = csa2_qb_swa_store(
                q_in, self.wq_b, self.wq_b_s, self.sw["q_b"], self.alpha, q_norm, swa_pool, swa_slots, kv_raw,
                self.kv_norm, self.eps, pos, rope_q, release_after_wait=image_in is not None,
            ).view(n, self.hl, self.hd)  # fmt: skip
            packed_q = None
        elif idxq_pack:
            packed_q = packed_early  # (the window rows went out on the side stream)
        else:
            packed_q = csa2_store_rows(
                swa, main, index, index_q,
                release_after_wait=image_in is not None or logits_early or self._store_releases_reindex(ctx, n),
                rows_ready=plans_final,
            )  # fmt: skip
        if side_q:
            torch.cuda.current_stream().wait_event(self._side_events[1])

        main_pool = main_table = topk = None
        if self.ratio:
            if self.is_index_source:
                # MV2-EXCEPTION(target): where the index weights join this stream is fixed at load; on SM103 the store
                # ahead waits for the compressed rows alone (the same kernels and bits either way)
                if wstream is not None and self._weights_at_indexer:
                    torch.cuda.current_stream().wait_event(self._weights_done)
                # multi-stream steps built the descriptors, hole flags and head weights ahead of the store; SM107 only
                # (`_fl_early`): the SM103 six-row scorer joins its head weights here and loads nothing before its wait
                self._index_topk(
                    ctx, x, packed_q, pos, side_w, full_logits_required=logits_early,
                    early_loads=logits_early and side is not None and self._fl_early,
                )  # fmt: skip
            o = self.owner
            main_pool, main_table, topk = _pool(ctx, o, GLOBAL), _table(ctx, o, GLOBAL), ctx.topk
        if late_q:
            torch.cuda.current_stream().wait_event(self._q_events[1])
        rows_out = None
        # MV2-EXCEPTION(target): a low-M pair decode-graph step defers the O-B to the next boundary (fixed at load).
        ob_deferred = bool(
            n
            and o_b_in_boundary
            and hc_ob_deferrable(n, self.wo_b, self.wo_b_s)
            and csa2_o_lowm_pair(n, self.o_a_w, self.wo_b, self.wo_b_s)
        )
        # on SM107 (`_direct_decode_forms`) the decode that rotates the query also rotates its output's RoPE channels
        # back for it; on SM103 a one-request six-row step does where its O-A reads that output as is
        # (`_sm103_rotate_oa`)
        rotate_oa = bool(
            self._sm103_rotate_oa
            and ob_deferred
            and rope_in_decode
            and n == _SM103_FORM_ROWS
            and ctx.nreq == 1
            and ctx.uniform
            and ctx.rows is None
            and image_in is not None
        )
        o_rope = ob_deferred and rope_in_decode and (self._direct_decode_forms or rotate_oa)
        if not ctx.paged:
            main_logical = main_mapping = None
            if self.ratio:
                # stock hands the staging kernel the selections and the owner's page mapping (no row map here)
                main_logical = topk
                main_mapping = csa2_main_mapping(
                    main_table,
                    ctx.rid,
                    _chunk_visible(ctx, self.ratio),
                    self.ratio,
                    ctx.kvm.kvm.max_seq_len // self.ratio,
                )
            lengths = [t1 - t0 for t0, t1, _, _ in ctx.segs]
            starts = [span - (t1 - t0) for t0, t1, _, span in ctx.segs]
            att = csa2_staged_context(
                q,
                self.attn_sink,
                swa_pool,
                ctx_reads,
                main_pool if self.ratio else None,
                main_logical,
                main_mapping,
                lengths,
                starts,
                self.index_topk if self.ratio else 0,
            )
        else:
            # As the engine's index-source / Reuse layers: the layer that picked the step's selections also stores the
            # pool row each resolves to; the later layers over the same
            # selections, owner and ratio read those rows unmapped.
            slots_out = main_slots = None
            if self.ratio:
                if self.is_index_source:
                    slots_out = torch.empty(
                        n, -(-topk.shape[1] // 64) * 64, dtype=torch.int64, device=dev
                    )
                    ctx.cache["slots"] = (self.owner, self.ratio, slots_out)
                    # the decoded main rows too, for the Reuse layers of this owner and ratio
                    image = self._main_image_bytes(n, slots_out.shape[1], dev)
                    if image:
                        rows_out = torch.empty(n, image, dtype=torch.uint8, device=dev)
                    ctx.cache["rows"] = (self.owner, self.ratio, rows_out)
                else:
                    owner, ratio, rows = ctx.cache.get("slots", (None, None, None))
                    main_slots = rows if (owner, ratio) == (self.owner, self.ratio) else None
            att = csa2_direct_decode(
                q,
                self.attn_sink,
                pos,
                ctx.rid,
                _pool(ctx, L, SWA),
                _table(ctx, L, SWA),
                self.window,
                self.scale,
                main_pool,
                main_table,
                topk,
                self.ratio,
                reads[L],
                visible[L],
                q_rope=(pos, rope_q) if rope_in_decode else None,
                slots_out=slots_out,
                main_slots=main_slots,
                rows_out=rows_out,
                rows_in=image_in,
                swa_ready=ready_rows or ready_swa_only,
                o_rope=o_rope,
                smem_carveout=self._direct_decode_carveout,
                cluster16=self._direct_decode_cluster16,
                paired_rows=self._sm103_single_request,
            )
        forms = (
            ("+image-out", rows_out is not None),
            ("+image-in", image_in is not None),
            ("+inverse-rope", rotate_oa),
            ("+ready-rows", ready_rows),
            ("+ready-swa", ready_swa_only),
            ("+owner-full", self._sm103_full_logits and logits_early),
            ("+o-rope", o_rope),
            ("+carveout0", self._direct_decode_carveout == 0),
        )
        _note(
            self, ctx, "direct_decode" + "".join(t for t, on in forms if on) if ctx.paged else "staged_context",
            "qb+swa-rows" if qb_swa else "fused-rows",
        )  # fmt: skip
        if ob_deferred:
            latent = csa2_o_a_lowm(
                att.view(n, -1), pos, rope_q, self.o_a_w, self.o_a_sf, rotated_back=o_rope,
                sm107_ll=self._sm107_ll, early_oa=rotate_oa and self._sm103_early_oa,
                oa_default_occupancy=rotate_oa and self._oa_default_occupancy,
                sm103_ll=self._sm103_single_request,
            )  # fmt: skip
            return hc_ob_unprojected(latent, self.wo_b, self.wo_b_s)
        # inverse RoPE + grouped o_a + o_b: the low-M pair over a bf16 latent at decode sizes, else over an MXFP8 latent
        out = (
            csa2_o_projection(
                att.view(n, -1),
                pos,
                rope_q,
                self.o_a_w,
                self.o_a_sf,
                self.o_a_mx,
                self.wo_b,
                self.sw["o_b"],
                self.alpha,
                wo_b_scale=self.wo_b_s,
                native_eager=True,
            )
            if n
            else att.new_empty(0, self.dim)
        )
        return out  # this rank's partial sum: the layer's all-reduce completes it
