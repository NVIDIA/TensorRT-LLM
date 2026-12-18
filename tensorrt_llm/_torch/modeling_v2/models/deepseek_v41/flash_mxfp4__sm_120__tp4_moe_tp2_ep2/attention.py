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
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.attention.backends.sparse.params import get_indexer_mqa_logits_elem_budget
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_compressor import (
    csa2_compressor_project,
    csa2_owner_slots,
    owner_slot_descriptors,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_packed import (
    csa2_indexer_plan,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_q_norm import (
    csa2_q_norm,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
    csa2_rope_inplace,
    csa2_stock_rope_table,
    csa2_store_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_swa_slots import (
    csa2_swa_slots,
)
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm._utils import maybe_pin_memory

from ..swa_tables import swa_table_static
from .ops.attention.csa2_fa2_attention import (
    csa2_fa2_context,
    csa2_fa2_decode,
    csa2_fa2_plan,
    csa2_fa2_workspace,
)
from .ops.attention.csa2_indexer_sm120 import csa2_indexer_decode_plan, csa2_indexer_sm120
from .ops.gemm.mxfp8_linear import mxfp8_linear, mxfp8_weight_scales

# `(role names)` of the manager's pools this module reads; spelled as in `CSA2CacheRole`.
SWA, GLOBAL, INDEX, COMP_KV, COMP_SCORE = (
    "SWA",
    "GLOBAL",
    "INDEX",
    "COMPRESSOR_KV",
    "COMPRESSOR_SCORE",
)

_WINDOW_ROWS = 128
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
                ("decode" if ctx.paged else "prefill")
                + ("-consumer" if m.uses_cands else "-source" if m.is_cand_source else "")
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
    # `hist_end` on the host (one int per request row), set with it: the ratio-2 owners' compression batch of the step
    # (`_replay_compression_batch`) is built from it without a device read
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


def _replay_compression_batch(ctx: "StepCtx", ratio: int) -> Optional[tuple]:
    """A context step with an unconsumed Encoder replay (`ctx.hist_rows`): the ratio-`ratio` compression batch of the
    owners from each request's group of its Global end on, as stock's encoder replay prepares it
    (`CSA2TrtllmMetadata._prepare_owner_tables`: owner start `min(end, max(start, hist_end - hist_end % ratio))`). The
    replay's historical rows lie below the Global claim, where the compressor-state pools hold no page (the state
    layer's two-token window ends at the claim; the converted table holds BAD_PAGE_INDEX there), so they must neither
    read nor write compressor state; their groups are in the cache already (`_unpublished_history`). None when no
    request's batch moves (no replay, or its start already at or past the group).

    -> `(rows int64 [m]` the step rows the batch reads, `starts`, `cu_seq`, `cu_comp` int32, `out int64 [g]` the plan's
    output row of each of the batch's groups (request-major, as `_owner_plan`'s `cu_comp`), `max_outputs)`."""
    if getattr(ctx, "hist_rows", None) is None or ctx.paged:
        return None

    def make():
        rows, starts, cu_seq, cu_comp, out, base, moved = [], [], [0], [0], [], 0, False
        for t0, t1, r, span in ctx.segs:
            start, h = span - (t1 - t0), int(ctx.hist_rows[r])
            first = start if h <= 0 else min(span, max(start, h - h % ratio))
            moved |= first != start
            rows.extend(range(t0 + first - start, t1))
            starts.append(first)
            cu_seq.append(cu_seq[-1] + span - first)
            groups = span // ratio - first // ratio
            cu_comp.append(cu_comp[-1] + groups)
            lead = (
                base + first // ratio - start // ratio
            )  # the plan's row of the batch's first group
            out.extend(range(lead, lead + groups))
            base += span // ratio - start // ratio
        if not moved:
            return None
        dev = ctx.pos.device

        def up(values, dtype):
            return maybe_pin_memory(torch.tensor(values, dtype=dtype)).to(dev, non_blocking=True)

        return (
            up(rows, torch.int64),
            up(starts, torch.int32),
            up(cu_seq, torch.int32),
            up(cu_comp, torch.int32),
            up(out, torch.int64),
            max(1, max(b - a for a, b in zip(cu_comp, cu_comp[1:]))),
        )

    return _per_rows(ctx, ("replay_batch", ratio), make)


def _swa_plan(ctx: StepCtx, ratios) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generation steps: the window slots of every layer, resolved once per step in one launch
    (`reads [layers, n, 128]` rows each query attends, `writes [layers, n]` its own row, `visible [layers, n]`)."""
    if ctx.swa is None:
        tables = ctx.kvm.swa_tables
        desc, ratio_t, floors = swa_table_static(tables, ratios)
        ctx.swa = csa2_swa_slots(
            ctx.pos, ctx.rid, tables, desc, ratio_t, floors[: ctx.nreq], _WINDOW_ROWS, _WINDOW_ROWS
        )
    return ctx.swa


def _swa_context_slots(ctx: StepCtx, layer: int, ratios) -> Tuple[torch.Tensor, torch.Tensor]:
    """Context chunks (`csa2_fa2_context`): the window rows every query reads `[n, 128]` and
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


# The attention plans (FlashInfer FA2, one per step geometry) and the generation steps' indexer plans live on the
# engine's cache manager (`_SM120_PLANS` names the attribute), released with it as the owners' plans are. A uniform
# generation step's plans (what the CUDA graphs capture) are kept at the addresses their graphs read, one per step
# shape; a context chunk's or a mixed-length step's are among the `_EAGER_PLANS` latest, the least recently used out.
_SM120_PLANS = "_modeling_v2_v41_sm120_plans"
_EAGER_PLANS = 4


def _kept_plan(ctx: StepCtx, key, make):
    """The plan of `key` (built by `make(workspace)` on first use, an eager step), kept as above."""
    kvm = getattr(ctx.kvm, "kvm", ctx.kvm)
    store = getattr(kvm, _SM120_PLANS, None)
    if store is None:
        store = (csa2_fa2_workspace(ctx.pos.device), {}, collections.OrderedDict())
        setattr(kvm, _SM120_PLANS, store)
    workspace, kept, eager = store
    plans = kept if ctx.paged and ctx.rows is None else eager
    plan = plans.get(key)
    if plan is None:
        assert not torch.cuda.is_current_stream_capturing(), (
            "a step shape's plans are built by an eager step"
        )
        plan = plans[key] = make(workspace)
    if plans is eager:
        eager.move_to_end(key)
        # (an evicted plan's last use is on this stream, before this step)
        while len(eager) > _EAGER_PLANS:
            eager.popitem(last=False)
    return plan


def _fa2_plan(ctx: StepCtx, rows: int, heads: int, width: int, scale: float):
    """The step's FA2 plan of `rows` queries over `width` rows each (`csa2_fa2_plan`), once per step and width."""
    if rows == 0:
        return None
    key = ("fa2", ctx.pos.device.index, rows, heads, width, scale)
    plan = ctx.cache.get(key)
    if plan is None:
        plan = ctx.cache[key] = _kept_plan(
            ctx, key, lambda ws: csa2_fa2_plan(rows, heads, width, scale, ws)
        )
    return plan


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
        self.is_index_source = layer_idx in cfg.index_source_layer_ids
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
        # grouped o_a: the checkpoint's E4M3 with per-row 1x32 UE8M0 scales, as every other projection (one MXFP8 GEMM
        # per group, `mxfp8_linear` over `[groups, o_rank, od]`)
        od = self.n_heads * self.hd // self.o_groups
        self.wo_a, self.wo_a_s = (
            buf(self.gl * self.o_rank, od, dtype=fp8),
            buf(self.gl * self.o_rank, od // 32, dtype=torch.uint8),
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

    def post_load(self) -> None:
        """After the weights are loaded: the fused q_a | kv weight, the swizzled scales the quantized GEMMs read, and
        (ratio-2 owners) the bf16 value | gate weight of the compressor (no fp32 concat is kept)."""
        self._prep_projections(self.wq_a.device)
        if self.is_owner and self.ratio == 2:
            self.c_wkvg_bf16 = torch.cat([self.c_wkv, self.c_wgate], 0).to(torch.bfloat16)

    # ---- helpers -----------------------------------------------------------------
    def _prep_projections(self, dev):
        """Fused q_a | kv weight, the grouped view of o_a and the 128x4-swizzled scales `mxfp8_linear` reads
        (`post_load`)."""
        self.w_qkv = torch.cat([self.wq_a, self.wkv], 0)
        self.w_qkv_s = torch.cat([self.wq_a_s, self.wkv_s], 0)
        self.wq_a.data, self.wkv.data = self.w_qkv[: self.q_rank], self.w_qkv[self.q_rank :]
        self.wq_a_s.data, self.wkv_s.data = self.w_qkv_s[: self.q_rank], self.w_qkv_s[self.q_rank :]
        od = self.wo_a.shape[1]
        self.o_a_w = self.wo_a.view(self.gl, self.o_rank, od)
        self.sw = {
            "qkv": mxfp8_weight_scales(self.w_qkv_s),
            "q_b": mxfp8_weight_scales(self.wq_b_s),
            "o_a": mxfp8_weight_scales(self.wo_a_s.view(self.gl, self.o_rank, od // 32)),
            "o_b": mxfp8_weight_scales(self.wo_b_s),
        }
        if self.is_index_source:
            self.sw["i_q_b"] = mxfp8_weight_scales(self.i_wq_b_s)

    def _index_weights(self, x):
        # the engine's index weights: the bf16 projection (`F.linear`, cuBLAS), then `(proj * scale)` into fp32 in a
        # second launch (the dense FP4 MQA logits read fp32 head weights, candidate consumers included)
        y = F.linear(x, self.i_wproj)
        return torch.mul(
            y,
            self.index_hd**-0.5 * self.index_heads**-0.5,
            out=torch.empty(y.shape, dtype=torch.float32, device=y.device),
        )

    def _index_plan(self, ctx):
        """The index owner's packed indexer groups of the step: a context chunk's (`csa2_indexer_plan`, stock's per-step
        plan: pieces bounded by the MQA-logits budget, merged up to 32768 rows), once per owner and step; a generation
        step's (`csa2_indexer_decode_plan`: one piece per request, the owner's position bound wide, so a captured graph
        replays it), once per step shape and ratio (`_kept_plan`)."""
        mp = ctx.kvm.kvm.max_seq_len // self.ratio
        if not ctx.paged:
            return _per_rows(
                ctx,
                ("plan", self.owner),
                lambda: csa2_indexer_plan(
                    ctx.segs, self.ratio, mp, self.logits_budget, ctx.pos.device
                ),
            )
        key = ("iplan", self.ratio)
        if key not in ctx.cache:
            rows = ctx.rows if ctx.rows is not None else (_rows_per_request(ctx),) * ctx.nreq
            ctx.cache[key] = _kept_plan(
                ctx,
                ("index", ctx.pos.device.index, rows, self.ratio, mp),
                lambda _: csa2_indexer_decode_plan(
                    rows, self.ratio, mp, self.logits_budget, ctx.pos.device
                ),
            )
        return ctx.cache[key]

    def _index_topk(self, ctx, x, q, w=None):
        """`q`: the index queries as the fused store quantized them, (data, scales). The step's selections into
        `ctx.topk` and, at the candidate source, its publication into `ctx.cands` (read by the consumer, layer 24)."""
        o = self.owner
        if w is None:
            w = self._index_weights(x)
        visible = (
            _swa_plan(ctx, self.ratios)[2][self.layer]
            if ctx.paged
            else _chunk_visible(ctx, self.ratio)
        )
        idx, cands = csa2_indexer_sm120(
            q,
            w,
            visible,
            _pool(ctx, o, INDEX),
            _table(ctx, o, GLOBAL),
            self.ratio,
            self.index_topk,
            self._index_plan(ctx),
            ctx.kvm.kvm.max_seq_len // self.ratio,
            (self.cand_block, self.cand_topk) if self.is_cand_source else None,
            ctx.cands if self.uses_cands else None,
        )
        if self.is_cand_source:
            ctx.cands = cands
        ctx.topk = idx

    # ---- forward -----------------------------------------------------------------
    def forward(self, x: torch.Tensor, ctx: StepCtx) -> torch.Tensor:
        return self._forward_fused(x, ctx)

    def _compress(self, ctx, x, pos):
        """Owner layers: this step's pooled latent rows (normalised, not rotated), their index-key projection, the flat
        GLOBAL pool row each is published at and the first position of its pair: the engine's compressor
        (`CSA2Compressor.project`: `csa2_compressor_project` over the bf16 projection) on the step's compressed groups
        (`_owner_plan`), for generation steps and context chunks alike (as the dep target)."""
        L = self.layer
        plan = _owner_plan(ctx, self.sources, self.ratios)
        _, slots, first, _, _, starts, ends, cu_comp = plan["owners"][L]
        if self.ratio == 2:
            src = F.linear(
                x, self.c_wkvg_bf16
            )  # the engine's `bf16_projection` of `wkv_gate` (cuBLAS)
            state = (
                _pool(ctx, L, COMP_KV),
                _pool(ctx, L, COMP_SCORE),
                _table(ctx, L, COMP_KV),
                _table(ctx, L, COMP_SCORE),
            )
        else:
            src = F.linear(x, self.c_wkv)
            state, starts, ends, cu_comp = (None,) * 4, plan["ends"], plan["ends"], plan["cu_seq"]
        replay = _replay_compression_batch(ctx, 2) if self.ratio == 2 else None
        if replay is not None:
            # An Encoder replay step: compress from each request's Global-end group on (stock's owner start), so the
            # historical rows read and write no compressor state; their output rows stay zero (and unpublished)
            rows, r_starts, r_cu_seq, r_cu_comp, out, r_max = replay
            lat = src.new_zeros(src.shape[0], self.c_norm.shape[0])
            k_raw = src.new_zeros(src.shape[0], self.i_wk.shape[0])
            if rows.numel():
                r_lat, r_k = csa2_compressor_project(
                    src.index_select(0, rows),
                    *state,
                    ends,
                    r_starts,
                    r_cu_seq,
                    r_cu_comp,
                    r_max,
                    self.c_norm,
                    self.eps,
                    self.i_wk,
                    self.ratio,
                )
                lat.index_copy_(0, out, r_lat[: out.shape[0]])
                k_raw.index_copy_(0, out, r_k[: out.shape[0]])
        else:
            lat, k_raw = csa2_compressor_project(
                src,
                *state,
                ends,
                starts,
                plan["cu_seq"],
                cu_comp,
                plan["max_outputs"],
                self.c_norm,
                self.eps,
                self.i_wk,
                self.ratio,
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

    def _forward_fused(self, x: torch.Tensor, ctx: StepCtx) -> torch.Tensor:
        """Same math as `_forward_torch`; cache rows are quantized and published by one fused launch, ropes run in
        place, attention and the indexer use the engine's kernels, the projections are MXFP8 GEMMs."""
        L, pos, n = self.layer, ctx.pos, x.shape[0]
        rope_q = csa2_stock_rope_table(ctx.rope[1 if self.ratio else 0])
        rope_c = csa2_stock_rope_table(ctx.rope[1]) if self.ratio else None
        if (
            ctx.paged
        ):  # the step's compressed groups of every owner, at the step's first layer on this stream
            _owner_plan(ctx, self.sources, self.ratios)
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
        side_w = comp = wstream = None
        if side is not None and full:
            fork, done = self._side_events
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
                comp = self._compress(ctx, x, pos) if owns else None
                if self.is_index_source and wstream is None:
                    side_w = self._index_weights(x)
                done.record()
        # q_a | kv in one MXFP8 projection (the activation quantized to MXFP8, the SM120 CUTLASS MXFP8 GEMM), as
        # Modeling V1's MXFP8 linears run on SM120; the q_norm runs once on the latent both Q-Bs read, and each query is
        # rotated right after its Q-B, so every attention kernel reads a rotated query
        qkv = mxfp8_linear(x, self.w_qkv, self.sw["qkv"])
        qr_raw, kv_raw = qkv[:, : self.q_rank], qkv[:, self.q_rank :]
        q_in = csa2_q_norm(qr_raw, self.q_norm, self.eps)
        side_q = side is not None and not full
        # Index-source / owner layers project the attention query on the side stream after their compression (the
        # engine's late query of FULL layers: off this stream's chain to the indexer; the attention waits for it).
        late_q = side is not None and full
        if side_q:
            fork, done = self._side_events
            fork.record()
        elif late_q:
            self._q_events[0].record()
        with torch.cuda.stream(side) if (side_q or late_q) else contextlib.nullcontext():
            if side_q:
                fork.wait()
            elif late_q:
                self._q_events[0].wait()
            if side_q or late_q:
                q_in.record_stream(side)
            q = mxfp8_linear(q_in, self.wq_b, self.sw["q_b"]).view(n, self.hl, self.hd)
            csa2_rope_inplace(q, pos, rope_q)
            if side_q:
                done.record()
            elif late_q:
                self._q_events[1].record()
        if side_q or late_q:
            q.record_stream(torch.cuda.current_stream())
        swa_pool = _pool(ctx, L, SWA).view(-1, 528)
        # a context chunk's rows are published in the pool first and read back through the window slots, as stock's
        # backend reads them
        if ctx.paged:  # generation: attention reads the window straight from the pool
            reads, writes, visible = _swa_plan(ctx, self.ratios)
            swa_slots = writes[L]
        else:
            ctx_reads, swa_slots = _swa_context_slots(ctx, L, self.ratios)
        swa = (swa_pool, swa_slots, kv_raw, (self.kv_norm, self.eps), (pos, rope_q, self.rd))
        main = index = index_q = None
        if (
            self.ratio and self.is_index_source
        ):  # this stream's half, next to the side stream's (joined below)
            index_q = mxfp8_linear(q_in, self.i_wq_b, self.sw["i_q_b"]).view(
                n, self.index_heads, self.index_hd
            )
            csa2_rope_inplace(index_q, pos, rope_c)
        if side is not None and full:
            torch.cuda.current_stream().wait_event(self._side_events[1])
            if wstream is not None:
                torch.cuda.current_stream().wait_event(self._weights_done)
            for t in (side_w, *(comp or ())):
                if t is not None:
                    t.record_stream(torch.cuda.current_stream())
        if owns:
            lat, k_raw, addr, first = comp if comp is not None else self._compress(ctx, x, pos)
            main = (_pool(ctx, L, GLOBAL).view(-1, 288), addr, lat, None, (first, rope_c, self.rd))
            index = (
                _pool(ctx, L, INDEX),
                addr,
                k_raw,
                (self.i_knorm, self.eps),
                (first, rope_c, self.rd),
            )
        packed_q = csa2_store_rows(swa, main, index, index_q)
        if side_q:
            torch.cuda.current_stream().wait_event(self._side_events[1])

        main_pool = main_table = topk = None
        if self.ratio:
            if self.is_index_source:
                self._index_topk(ctx, x, packed_q, side_w)
            o = self.owner
            main_pool, main_table, topk = _pool(ctx, o, GLOBAL), _table(ctx, o, GLOBAL), ctx.topk
        if late_q:
            torch.cuda.current_stream().wait_event(self._q_events[1])
        _note(self, ctx, "fa2-decode" if ctx.paged else "fa2-context", "fused-rows")
        # SM120 (the V1 path's `CSA2FlashInfer`): every query's window rows and its selections mapped through the
        # owner's page table, dequantized to BF16, FlashInfer FA2 over them with the sink; a generation step stages
        # every row (graph-safe), a context chunk its distinct rows
        main_flat = main_vis = None
        if self.ratio:
            main_flat = main_pool.view(-1, 288)
            main_vis = visible[L] if ctx.paged else _chunk_visible(ctx, self.ratio)
        plan = _fa2_plan(
            ctx, n, self.hl, _WINDOW_ROWS + (topk.shape[1] if self.ratio else 0), self.scale
        )
        if ctx.paged:
            att = csa2_fa2_decode(
                q, self.attn_sink, swa_pool, reads[L], main_flat, main_table, topk, main_vis,
                ctx.rid, self.ratio, self.scale, plan,
            )  # fmt: skip
        else:
            att = csa2_fa2_context(
                q, self.attn_sink, swa_pool, ctx_reads, main_flat, main_table, topk, main_vis,
                ctx.rid, self.ratio, self.scale, plan,
            )  # fmt: skip
        if not n:
            return att.new_empty(0, self.dim)
        # every head's RoPE tail rotated back (in place), then the grouped O-A (one MXFP8 GEMM per group of this rank)
        # and O-B, each over its MXFP8-quantized input; the result is this rank's partial sum, which the layer's
        # all-reduce completes
        att = att.view(n, self.hl, self.hd)
        csa2_rope_inplace(att, pos, rope_q, True)
        latent = mxfp8_linear(att.view(n, -1), self.o_a_w, self.sw["o_a"])
        return mxfp8_linear(latent, self.wo_b, self.sw["o_b"])
