# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The context-chunk indexer as stock runs it (`CSA2Indexer._run_packed_group`).

Per packed group of query rows, each request's compressed index-key prefix is gathered into one buffer
(`gather_prefix_keys_`), scored with DeepGEMM's non-paged FP4 MQA logits (each row bounded to its own request's
visible keys, so logits column `j` is compressed position `j`), keys without a page masked (`mask_packed_logits_`),
the row's Top-K taken by stock's prefill selector (the self-sampling GVR engine from 8192 columns, the exact CuTe
radix below) and the picks finalized ascending (`finalize_selection_`). The candidate source publishes its block
candidates from the same packed logits (`candidate_block_max_` -> radix block Top-K -> `expand_candidates_`).

`csa2_indexer_plan` is the host plan of a step (stock's `CSA2TrtllmMetadata._prepare_indexer_plans` for context
rows): request pieces sized for the padded logits allocation, merged while a group stays within `chunk` rows
and the logits budget, all descriptors in one upload.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.attention.backends.sparse.params import mqa_logits_tile_rows
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._utils import maybe_pin_memory

from .csa2_indexer_decode import _is_valid_queries, dequantize_queries, pack_queries
from .csa2_pack_rows import csa2_unpack_rows
from .csa2_rows_io import csa2_gather_rows_footer, csa2_row_addr

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused.prefill import (
        PrefillWorkspace,
    )


_SPARSE_BLOCK = 8  # the sparse-logits kernel's block: candidate ids are 8-key blocks
_SELF_SAMPLING_MIN_COLUMNS = (
    8192  # stock's `_SELF_SAMPLING_PREFILL_MIN_COLUMNS`: narrower rows keep the exact radix
)
_SELECTORS: dict = {}


def _columns(width: int) -> int:
    return -(-width // 256) * 256  # DeepGEMM pads each compressed logits row to 256 columns


def csa2_indexer_plan(
    segs, ratio: int, max_positions: int, budget: int, device, chunk: int = 32768
):
    """Stock's packed indexer groups of a context step (a setup helper: host planning, one upload).

    `segs` are the step's `(first row, one past the last, request row, span)` in row order (rows hold positions
    `span - (last - first) .. span - 1`). Returns `(groups, descriptors)`: `groups` a list of `(first row, one past
    the last, width, keys, first piece, one past the last piece)`, `descriptors` int32 `[pieces, 5]` on `device`,
    a piece being `(request row, key width, key offset, first query row, row in group)`."""

    def tile_rows(width: int) -> int:
        return mqa_logits_tile_rows(_columns(width), budget, 16)  # 128 / minimum 8 FP4 heads

    raw: List[list] = []
    for t0, t1, r, span in segs:
        if t1 <= t0:
            continue
        prefix = span - (t1 - t0)
        widest = min(max_positions, span // ratio)
        step = min(chunk, tile_rows(widest))
        for start in range(t0, t1, step):
            stop = min(start + step, t1)
            width = min(max_positions, (prefix + stop - t0) // ratio)
            piece = (start, stop, width, r)
            if raw and width > 0 and raw[-1][-1][2] > 0:
                group = raw[-1]
                merged = max(width, *(p[2] for p in group))
                if stop - group[0][0] <= min(chunk, tile_rows(merged)):
                    group.append(piece)
                    continue
            raw.append([piece])
    groups, rows = [], []
    for pieces in raw:
        first, last = pieces[0][0], pieces[-1][1]
        lo, keys, width = len(rows), 0, 0
        if pieces[0][2] > 0:
            for start, stop, w, r in pieces:
                rows.append((r, w, keys, start, start - first))
                keys += w
                width = max(width, w)
        groups.append((first, last, width, keys, lo, len(rows)))
    desc = torch.from_numpy(np.asarray(rows, dtype=np.int32).reshape(-1, 5))
    return groups, maybe_pin_memory(desc).to(device, non_blocking=True)


def _selector(k: int, width: int, heuristic: bool, deterministic: bool = False):
    """Stock's prefill Top-K (`CSA2Indexer.top_k` / `narrow_prefill_top_k`), one module per configuration;
    `deterministic`: the GVR engine's deterministic build, for identical replicas (`replica_deterministic_select`)."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
    from tensorrt_llm._torch.modules.top_k import TopK, TopKImplementation

    exact = (
        TopKImplementation.CUTE_DSL_RADIX
        if IS_CUTLASS_DSL_AVAILABLE
        else TopKImplementation.CUDA_RADIX
    )
    gvr = (
        heuristic
        and IS_CUTLASS_DSL_AVAILABLE
        and k in (512, 1024, 2048)
        and width >= _SELF_SAMPLING_MIN_COLUMNS
    )
    impl = TopKImplementation.CUTE_DSL_GVR if gvr else exact
    det = bool(gvr and deterministic)
    if (k, impl, det) not in _SELECTORS:
        _SELECTORS[k, impl, det] = TopK(
            k, prefill_implementation=impl, **({"gvr_deterministic": True} if det else {})
        )
    return _SELECTORS[k, impl, det]


def load_gvr_v2_prefill(device: torch.device) -> bool:
    """Load the optional CuTe DSL kernel during model setup on SM103."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import is_sm103_device
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    return IS_CUTLASS_DSL_AVAILABLE and is_sm103_device(device)


def reserve_gvr_v2_prefill(
    device: torch.device, max_rows: int, max_keys: int = 524288
) -> PrefillWorkspace:
    """Reserve at most one packed group for all index layers on this rank."""
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused.prefill import (
        PrefillWorkspace,
    )

    return PrefillWorkspace(device, min(max_rows, 32768), max_keys)


def gvr_v2_max_rows(max_rows: int, max_keys: int, budget: int) -> int:
    """Largest eligible group under the packed planner's row and padded-logit limits."""
    # Within one 256-column bucket the row cap is fixed and the widest prefix is
    # the easiest to admit. Later buckets cannot have a higher row cap.
    for columns in range(_SELF_SAMPLING_MIN_COLUMNS, _columns(max_keys) + 1, 256):
        width = min(columns, max_keys)
        rows = min(max_rows, 32768, mqa_logits_tile_rows(columns, budget, 16))
        if gvr_v2_group_supported((0, rows, width, width, 0, 1)):
            return rows
    return 0


def gvr_v2_group_supported(group: tuple) -> bool:
    """Check the staged prefix limits and the cost of materializing dense logits."""
    first, last, width, keys, p0, p1 = group
    rows = last - first
    return (
        p1 - p0 == 1
        and keys == width
        and 1 <= rows <= 65536
        and _SELF_SAMPLING_MIN_COLUMNS <= width <= 524288
        and (width > 47616 or rows * (-(-width // 8) * 8) > 1 << 29)
    )


def _run_group(
    group,
    desc,
    data,
    scale,
    ww,
    exact_heads,
    vis,
    pages,
    table,
    ratio,
    topk,
    max_positions,
    out,
    cands,
    want_cand,
    heuristic,
    scheds,
    fused_prefix: PrefillWorkspace | None = None,
    shared: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    prefix_ready: bool = False,
    deterministic=False,
    pool_bytes=0,
) -> int:
    """One packed group (stock's `_run_packed_group`): its picks into `out` (and candidates into `cands`) rows. A
    function of its own, as stock's, so a group's gathered keys and logits are freed before the next group allocates
    (a loop variable would keep up to a logits budget alive across the next group's allocation). Returns the group's
    logits width."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import (
        candidate_block_max_,
        expand_candidates_,
        finalize_selection_,
        gather_prefix_keys_,
        mask_packed_logits_,
    )
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import _run_mqa_logits
    from tensorrt_llm.deep_gemm import fp8_fp4_mqa_logits, get_mqa_logits_metadata

    first, last, width, keys, p0, p1 = group
    rows, dev = last - first, ww.device
    if shared is not None:
        kdata, kscale, valid = (t[:keys] for t in shared)
    else:
        buffers = fused_prefix.try_key_buffers(rows, keys) if fused_prefix is not None else None
        if buffers is None:
            kdata = torch.empty(keys, 64, dtype=torch.int8, device=dev)
            kscale = torch.empty(keys, dtype=torch.int32, device=dev)
        else:
            kdata, kscale = buffers
        valid = torch.empty(keys, dtype=torch.bool, device=dev)
    if shared is not None and prefix_ready:
        # Adjacent tiles can have the same compressed width but different causal ends.
        row_ends = vis[first:last].clamp(0, width).int()
        zeros = row_starts = torch.zeros_like(row_ends)
        row_lengths = row_ends
        row_widths = None  # candidate exchange never uses the shared prefix
    else:
        bounds = torch.empty(5, rows, dtype=torch.int32, device=dev)
        gather_prefix_keys_(
            pages,
            table,
            vis,
            desc[p0:p1],
            128 // ratio,
            max_positions,
            kdata,
            kscale,
            valid,
            bounds,
        )
        row_starts, row_ends, row_lengths, row_widths, zeros = bounds.unbind(0)
    if fused_prefix is not None:
        ids = fused_prefix.try_topk(
            data[first:last].contiguous().view(torch.int8),
            scale[first:last].contiguous().view(torch.int32).reshape(rows, 32),
            ww[first:last].contiguous(),
            kdata,
            kscale,
            row_ends,
        )
        if ids is not None:
            picks = out[first:last]
            picks.copy_(ids)
            finalize_selection_(
                picks, width, valid=valid, row_starts=row_starts, row_lengths=row_lengths
            )
            return -(-width // 8) * 8
    sched = None
    if (
        p1 - p0 > 1 and exact_heads
    ):  # DeepGEMM's per-SM split of a multi-request group (`_packed_group_schedule`)
        sched = None if scheds is None else scheds.get(first)
        if sched is None:
            sched = get_mqa_logits_metadata(row_starts, row_ends, keys, data.shape[1])
            if scheds is not None:
                scheds[first] = sched
    max_seqlen_k = -(-width // 8) * 8

    def run():
        return fp8_fp4_mqa_logits(
            (data[first:last], scale[first:last]),
            (kdata, kscale),
            ww[first:last],
            row_starts,
            row_ends,
            clean_logits=False,
            max_seqlen_k=max_seqlen_k,
            schedule_meta=sched,
        )

    logits = run() if pool_bytes is None else _run_mqa_logits(dev, max_seqlen_k, run, pool_bytes)
    mask_packed_logits_(logits, valid, row_starts, row_lengths)
    cols = logits.shape[1]
    if cands is not None:
        block, nblocks = want_cand
        blocks = torch.empty(rows, -(-cols // block), dtype=torch.float32, device=dev)
        counts = torch.empty(rows, dtype=torch.int32, device=dev)
        candidate_block_max_(
            logits, valid, 0, vis, first, row_starts, row_ends, row_widths, blocks, counts, block, 1
        )
        selected = torch.full((rows, nblocks), -1, dtype=torch.int32, device=dev)
        if (
            deterministic
        ):  # the radix kernel's picks among tied block maxima may differ between calls
            from .csa2_indexer_decode import stable_topk_

            stable_topk_(blocks, selected, zeros, counts)
        else:
            torch.ops.trtllm.indexer_topk_prefill(blocks, zeros, counts, selected, nblocks)
        expand_candidates_(
            selected,
            blocks,
            vis,
            first,
            row_widths,
            cands[0][first:last],
            block,
            cands[1][first:last],
            cands[2][first:last].view(-1),
            _SPARSE_BLOCK,
        )
    scores = logits
    # stock pads the CuTe selectors' scores to 32-byte rows (`select_prepared_scores`)
    if scores.stride(1) != 1 or scores.stride(0) % 8 or scores.data_ptr() % 32 or cols % 8:
        scores = torch.nn.functional.pad(scores.contiguous(), (0, -cols % 8), value=-torch.inf)
    picks = out[first:last]
    sel = _selector(topk, cols, heuristic, deterministic)
    if deterministic and not getattr(sel, "gvr_deterministic", False):
        # the exact radix kernel would run: its picks among tied scores may differ between calls
        from .csa2_indexer_decode import stable_topk_

        stable_topk_(scores, picks, zeros, row_lengths)
    else:
        sel(scores, picks, is_prefill=True, row_starts=zeros, row_ends=row_lengths)
    finalize_selection_(picks, cols, valid=valid, row_starts=row_starts, row_lengths=row_lengths)
    return cols


class Csa2IndexerTopkPacked(OpWrapper):
    """Per context row the `topk` best compressed positions (ascending, `-1` past the row's picks), scored group by
    group over packed prefixes; the same picks as `csa2_indexer_topk_prefill` up to ties at the k-th score.

    `q` is the index query pair `csa2_store_rows` quantized (data int8 `[n, h, 64]`, scales uint8 `[n, h, 4]`) or
    bf16 `[n, h, 128]`, `w` `[n, h]` fp32 (already scaled head weights), `visible` int `[n]` each row's visible
    compressed positions (`(pos + 1) // ratio`), `index_pool` `[pages, 128 // ratio, 68]` uint8 (the engine's native
    footer pages), `table` the owner's GLOBAL page table, `plan` the step's `csa2_indexer_plan`, `max_positions` the
    pool's position bound. `want_cand=(block, blocks)` (the candidate source) also returns `(positions [n, cw],
    block_ids [n, cw // 8], counts [n, 1])` int32 as `csa2_publish_candidates`. `scheds` (optional dict) keeps the
    multi-request groups' DeepGEMM schedules for the step's other layers over the same plan and `visible`.
    Pass the reserved `fused_prefix` workspace only for a fully mapped CEP2 prefix. Returns
    `(picks [n, min(topk, columns)], candidates or None)`, `columns` the widest group's logits width; eager only.
    `deterministic` (identical attention replicas, `limits.replica_deterministic_select`): the GVR selector runs its
    deterministic build (ties admitted lowest column first), and where the exact radix kernel would run (narrow rows,
    the candidate source's block top-k) the stable top-k (`stable_topk_`, ties to the smaller column), so two replicas
    holding the same scores pick and publish alike.
    `pool_bytes`: where the logits are allocated (same logits): 0 in the engine's MQA-logits pool, which keeps a segment
    for every larger width; a byte count in its bounded pool, one segment per device seeded once with that many bytes
    (the largest logits of any group; other allocations may borrow it on OOM); None by the default allocator.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="ratio 1: one 600-row chunk after 900 tokens of history",
            spec=dict(ratio=1, reqs=[(900, 600)]),
        ),
        Cell(
            why="ratio 2: three requests (long and short histories) in one group",
            spec=dict(ratio=2, reqs=[(3000, 300), (200, 120), (0, 50)]),
        ),
        Cell(
            why="ratio 1: a 2500-row chunk split into pieces by a small logits budget",
            spec=dict(ratio=1, reqs=[(1000, 2500)], budget=1 << 20),
        ),
        Cell(
            why="ratio 1, the candidate source: two requests of 400 and 90 rows",
            spec=dict(ratio=1, reqs=[(1200, 400), (60, 90)], cand=True),
        ),
        Cell(
            why="ratio 1, 9000+ visible keys: the self-sampling GVR selector",
            spec=dict(ratio=1, reqs=[(9500, 200)]),
        ),
        Cell(
            why="ratio 2: fused Top-512 with a partial final query tile",
            spec=dict(ratio=2, reqs=[(98304, 17)], fused_prefix=True),
        ),
        Cell(
            why="TP16 attention replicas: the deterministic GVR selector, 9000+ visible keys",
            spec=dict(ratio=1, reqs=[(9500, 200)], deterministic=True),
        ),
        Cell(
            why="TP16 attention replicas: narrow rows (the stable top-k) and the candidate source's blocks",
            spec=dict(ratio=1, reqs=[(1200, 400), (60, 90)], cand=True, deterministic=True),
        ),
    )
    note = """
    Picks agree with the dense reference up to ties at the k-th score (the test gates the share of agreeing picks),
    and the unreachable (-1) picks agree exactly; the candidate positions are gated as `csa2_publish_candidates`.
    """

    def __call__(
        self,
        q,
        w: torch.Tensor,
        visible: torch.Tensor,
        index_pool: torch.Tensor,
        table: torch.Tensor,
        ratio: int,
        topk: int,
        plan,
        max_positions: int,
        want_cand: Optional[Tuple[int, int]] = None,
        heuristic: bool = True,
        scheds: Optional[dict] = None,
        fused_prefix: PrefillWorkspace | None = None,
        deterministic: bool = False,
        pool_bytes: Optional[int] = 0,
    ) -> tuple:
        groups, desc = plan
        data, scale = pack_queries(q)
        n, heads = data.shape[:2]
        dev = w.device
        hp = next(h for h in (8, 16, 32, 64) if h >= heads)
        ww = w.float().contiguous()
        if hp != heads:  # zero weights make the padded heads exact no-ops
            data = torch.nn.functional.pad(data, (0, 0, 0, hp - heads))
            scale = torch.nn.functional.pad(scale, (0, hp - heads))
            ww = torch.nn.functional.pad(ww, (0, hp - heads))
        pages = index_pool.view(-1, 64, 1, 68)
        if table.dtype != torch.int32 or table.stride(-1) != 1:
            table = table.to(torch.int32).contiguous()
        vis = visible.contiguous()
        out = torch.full((n, topk), -1, dtype=torch.int32, device=dev)
        cands = None
        if want_cand is not None:
            block, nblocks = want_cand
            cw = -(-(nblocks * block) // (4 * _SPARSE_BLOCK)) * 4 * _SPARSE_BLOCK
            cands = (
                torch.full((n, cw), -1, dtype=torch.int32, device=dev),
                torch.zeros(n, cw // _SPARSE_BLOCK, dtype=torch.int32, device=dev),
                torch.zeros(n, 1, dtype=torch.int32, device=dev),
            )
        if deterministic or not (
            ratio == 2 and topk == 512 and heads == 32 and heuristic and want_cand is None
        ):
            fused_prefix = None
        shared = None
        if (
            fused_prefix is not None
            and len(groups) > 1
            and table.shape[0] == 1
            and all(gvr_v2_group_supported(group) for group in groups)
            and all(a[2] <= b[2] for a, b in zip(groups, groups[1:]))
        ):
            # Claim once for the largest dimensions. Gather the widest prefix first.
            # Clearing a shorter tile's padding then touches only keys we no longer need.
            keys = groups[-1][2]
            buffers = fused_prefix.try_key_buffers(max(g[1] - g[0] for g in groups), keys)
            if buffers is not None:
                shared = (*buffers, torch.empty(keys, dtype=torch.bool, device=dev))
        cols_out = 0
        prefix_ready = False
        for group in reversed(groups) if shared is not None else groups:
            if group[2] > 0 and group[3] > 0:  # rows without a visible key keep -1
                cols_out = max(
                    cols_out,
                    _run_group(
                        group,
                        desc,
                        data,
                        scale,
                        ww,
                        heads == hp,
                        vis,
                        pages,
                        table,
                        ratio,
                        topk,
                        max_positions,
                        out,
                        cands,
                        want_cand,
                        heuristic,
                        scheds,
                        fused_prefix=fused_prefix
                        if fused_prefix is not None and gvr_v2_group_supported(group)
                        else None,
                        shared=shared,
                        prefix_ready=prefix_ready,
                        deterministic=deterministic,
                        pool_bytes=pool_bytes,
                    ),
                )
                prefix_ready = shared is not None
        k = min(topk, max(cols_out, 8))
        return (out if k == topk else out[:, :k].contiguous()), cands

    def reference(
        self,
        q,
        w,
        visible,
        index_pool,
        table,
        ratio,
        topk,
        plan,
        max_positions,
        want_cand=None,
        heuristic=True,
        scheds=None,
        fused_prefix: PrefillWorkspace | None = None,
        deterministic=False,
        pool_bytes=0,
    ) -> torch.Tensor:
        """Dense fp32 scores of every row over its request's visible positions (unmapped pages -inf), the best
        `topk` ascending, -1 padded to the op's width. The plan's descriptors give each row's request."""
        groups, desc = plan
        qf = dequantize_queries(q).float()
        n, dev = qf.shape[0], qf.device
        rid = torch.full((n,), -1, dtype=torch.long)
        cols_out = 0
        d = desc.cpu().long()
        for first, last, width, keys, p0, p1 in groups:
            if width <= 0 or keys <= 0:
                continue
            cols_out = max(cols_out, -(-width // 8) * 8)
            starts = [int(x) for x in d[p0:p1, 3]] + [last]
            for i, p in enumerate(range(p0, p1)):
                rid[starts[i] : starts[i + 1]] = int(d[p, 0])
        k = min(topk, max(cols_out, 8))
        out = torch.full((n, k), -1, dtype=torch.int32, device=dev)
        live = (rid >= 0).nonzero().view(-1).to(dev)
        if cols_out == 0 or live.numel() == 0:
            return out
        r = rid.to(dev)[live]
        cols = torch.arange(cols_out, device=dev)
        addr = csa2_row_addr(
            table, r.unsqueeze(-1).expand(-1, cols_out), cols.expand(len(r), -1), 128 // ratio
        )
        kf = csa2_unpack_rows(csa2_gather_rows_footer(index_pool, addr), "index", torch.float32)
        s = (torch.einsum("nhd,nkd->nhk", qf[live], kf).relu() * w[live].float().unsqueeze(-1)).sum(
            1
        )
        ok = (cols[None] < visible.long()[live, None].clamp(max=max_positions)) & (addr >= 0)
        s = s.masked_fill(~ok, float("-inf"))
        top = s.topk(min(k, cols_out), dim=-1)
        idx = torch.where(
            top.values > float("-inf"), top.indices, torch.full_like(top.indices, 1 << 30)
        )
        idx = idx.sort(dim=-1).values
        out[live, : idx.shape[1]] = torch.where(idx == 1 << 30, -1, idx).int()
        return out

    def is_valid(
        self,
        q,
        w,
        visible,
        index_pool,
        table,
        ratio,
        topk,
        plan,
        max_positions,
        want_cand=None,
        heuristic=True,
        scheds=None,
        fused_prefix: PrefillWorkspace | None = None,
        deterministic=False,
        pool_bytes=0,
    ) -> None:
        _is_valid_queries(q, w, visible, visible, index_pool, table, ratio, topk)
        groups, desc = plan
        assert (
            desc.dtype == torch.int32
            and desc.dim() == 2
            and desc.shape[1] == 5
            and desc.is_contiguous()
        ), "plan: the groups and int32 [pieces, 5] descriptors of `csa2_indexer_plan`"
        assert all(g[1] <= w.shape[0] and g[5] <= desc.shape[0] for g in groups), (
            "the plan covers this step's rows"
        )
        if fused_prefix is not None and not deterministic:
            assert ratio == 2 and topk == 512 and heuristic and want_cand is None
            assert w.shape[1] == 32
            # Certification only. Serving checks the manager's host mapping before dispatch.
            for group in groups:
                first, last, width, _, p0, _ = group
                if (
                    not gvr_v2_group_supported(group)
                    or last - first > fused_prefix.pool.capacity
                    or width > fused_prefix.max_keys
                ):
                    continue
                assert width <= max_positions, "fused prefix exceeds max_positions"
                request = int(desc[p0, 0])
                columns = (width + 63) // 64
                assert 0 <= request < table.shape[0] and columns <= table.shape[1], "prefix table"
                pages = table[request, :columns]
                assert ((pages >= 0) & (pages < index_pool.shape[0])).all(), "unmapped fused prefix"
        assert visible.dtype in (torch.int32, torch.int64) and max_positions > 0
        assert index_pool.data_ptr() % 16 == 0, "the prefix gather reads 16-byte aligned pages"


csa2_indexer_topk_packed = Csa2IndexerTopkPacked()
