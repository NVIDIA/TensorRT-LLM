# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CSA2 indexer of the SM120 ModelCore: per query row the `topk` best compressed positions, as the V1 path scores
them on SM120.

On SM120 the shared `CSA2Indexer` serves every indexed row through packed groups (`CSA2TrtllmMetadata` plans decode
rows into them too: its native paged decode is SM100-only), with the exact CUDA radix Top-K (its CuTe DSL selectors
are SM100-only there). Per group of query rows (`csa2_indexer_plan`): each request's compressed index-key prefix is
gathered into one buffer (`gather_prefix_keys_`, SIMT CuTe DSL), scored with DeepGEMM's dense FP4 MQA logits
(`fp8_fp4_mqa_logits`, which has an SM120 form for 16 / 32 / 64 heads; each row bounded to its own request's visible
keys, so logits column `j` is compressed position `j`), keys without a page masked (`mask_packed_logits_`), and:

- an index source: the row's Top-K by the CUDA radix `indexer_topk_prefill` over its visible columns, finalized
  ascending with -1 padding (`finalize_selection_`);
- the candidate source (`want_cand = (block, blocks)`, layer 20 of the 1017 checkpoint), in addition: the block
  maxima of the same logits (`candidate_block_max_`), the radix Top-K of the blocks and their expansion to positions
  (`expand_candidates_`), published as `(positions [n, cw], block ids [n, cw / 8], counts [n, 1])` int32;
- a candidate consumer (`cands`, layer 24 over layer 20's candidates; the SM120 port of the old stack's
  `CandidateConsumerIndexer`, a93d4337c8): the same dense logits of the consumer's queries, read at its source's
  published candidate positions (-inf at or past the row's visible length), the radix Top-K over the leading
  `counts` candidate columns, mapped back to positions ascending (`map_selection_`).

Generation steps run the same groups under CUDA-graph capture: `csa2_indexer_decode_plan` gives every request one
piece as wide as the owner's position bound (as V1's captured and decode rows, so a replay sees newly published
keys; each row is still bounded by its own visible length on the device), so the plan is static per step shape and
nothing in the call syncs with the host.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_decode import (
    pack_queries,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_packed import (
    csa2_indexer_plan,
)

_SPARSE_BLOCK = 8  # the candidate publication's sparse block (stock's `_sparse_block(8)`)
_HEADS = (16, 32, 64)  # the SM120 FP4 MQA-logits head counts (no 8-head form on consumer Blackwell)
_NATIVE_ROWS, _ROW_BYTES = (
    64,
    68,
)  # an index page: 64 rows of 64 E2M1 data bytes, then their 4 UE8M0 scale bytes


def csa2_indexer_decode_plan(
    rows: Sequence[int], ratio: int, max_positions: int, budget: int, device
) -> Tuple[list, torch.Tensor]:
    """The packed groups of a generation step whose requests have `rows[r]` consecutive query rows each (a setup
    helper: host planning, one upload; build it on an eager step and keep it for the step shape). Every request is
    one piece `max_positions` wide (`csa2_indexer_plan` of spans past the bound), so the plan does not depend on the
    step's positions."""
    segs, t = [], 0
    for r, k in enumerate(rows):
        segs.append((t, t + k, r, ratio * max_positions + k))
        t += k
    return csa2_indexer_plan(segs, ratio, max_positions, budget, device)


def _run_group(
    group,
    desc,
    data,
    scale,
    ww,
    vis,
    pages,
    table,
    ratio,
    topk,
    max_positions,
    out,
    pub,
    want_cand,
    cands,
):
    """One packed group: its rows' picks into `out` (and, for the candidate source, its publication into `pub`). A
    function of its own, as stock's `_run_packed_group`, so a group's gathered keys and logits are freed before the
    next group allocates."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import (
        candidate_block_max_,
        expand_candidates_,
        finalize_selection_,
        gather_prefix_keys_,
        map_selection_,
        mask_packed_logits_,
    )
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import _run_mqa_logits
    from tensorrt_llm.deep_gemm import fp8_fp4_mqa_logits

    first, last, width, keys, p0, p1 = group
    rows, dev = last - first, ww.device
    kdata = torch.empty(keys, 64, dtype=torch.int8, device=dev)
    kscale = torch.empty(keys, dtype=torch.int32, device=dev)
    valid = torch.empty(keys, dtype=torch.bool, device=dev)
    bounds = torch.empty(5, rows, dtype=torch.int32, device=dev)
    gather_prefix_keys_(
        pages, table, vis, desc[p0:p1], 128 // ratio, max_positions, kdata, kscale, valid, bounds
    )
    row_starts, row_ends, row_lengths, row_widths, zeros = bounds.unbind(0)
    max_seqlen_k = -(-width // 8) * 8
    # no per-SM schedule: the V1 path passes none off SM100 (`_packed_group_schedule`)
    logits = _run_mqa_logits(
        dev,
        max_seqlen_k,
        lambda: fp8_fp4_mqa_logits(
            (data[first:last], scale[first:last]),
            (kdata, kscale),
            ww[first:last],
            row_starts,
            row_ends,
            clean_logits=False,
            max_seqlen_k=max_seqlen_k,
        ),
    )
    mask_packed_logits_(logits, valid, row_starts, row_lengths)
    picks = out[first:last]
    if want_cand is not None:
        block, nblocks = want_cand
        blocks = torch.empty(rows, -(-logits.shape[1] // block), dtype=torch.float32, device=dev)
        counts = torch.empty(rows, dtype=torch.int32, device=dev)
        candidate_block_max_(
            logits, valid, 0, vis, first, row_starts, row_ends, row_widths, blocks, counts, block, 1
        )
        selected = torch.full((rows, nblocks), -1, dtype=torch.int32, device=dev)
        torch.ops.trtllm.indexer_topk_prefill(blocks, zeros, counts, selected, nblocks)
        expand_candidates_(
            selected,
            blocks,
            vis,
            first,
            row_widths,
            pub[0][first:last],
            block,
            pub[1][first:last],
            pub[2][first:last].view(-1),
            _SPARSE_BLOCK,
        )
    if cands is None:
        torch.ops.trtllm.indexer_topk_prefill(logits, zeros, row_lengths, picks, topk)
        finalize_selection_(
            picks, logits.shape[1], valid=valid, row_starts=row_starts, row_lengths=row_lengths
        )
        return
    # a candidate consumer: the dense scores at the source's candidate positions, the Top-K of the leading `counts`
    # columns, mapped back to positions (the old stack's `candidate_logits` + the shared mapped selection)
    positions = cands[0][first:last]
    counts = cands[2][first:last].reshape(-1)
    scores = logits.gather(1, positions.long().clamp(0, logits.shape[1] - 1))
    usable = (positions >= 0) & (positions < row_lengths[:, None])
    scores = scores.masked_fill(~usable, float("-inf")).contiguous()
    torch.ops.trtllm.indexer_topk_prefill(scores, zeros, counts, picks, topk)
    map_selection_(picks, positions, counts)


def _dequant_queries(q) -> torch.Tensor:
    """fp32 `[n, h, 128]` queries on the fp4 grid the kernel scores (a `(data, scales)` pair is decoded)."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (
        csa2_pack_rows,
        csa2_unpack_rows,
    )

    if isinstance(q, tuple):
        data, scales = q
        n, heads = data.shape[:2]
        rows = torch.cat(
            [
                data.contiguous().view(torch.uint8).view(n * heads, 64),
                scales.contiguous().view(torch.uint8).reshape(n * heads, 4),
            ],
            dim=-1,
        )
    else:
        n, heads = q.shape[:2]
        rows = csa2_pack_rows.reference(q.reshape(n * heads, 128), "index")
    return csa2_unpack_rows.reference(rows, "index", torch.float32).view(n, heads, 128)


def _request_keys(index_pool, table, r, span, ratio):
    """fp32 keys `[span, 128]` of request `r`'s compressed positions `0 .. span - 1` and whether each has a page."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (
        csa2_unpack_rows,
    )

    rpp = 128 // ratio
    dev = index_pool.device
    p = torch.arange(span, device=dev)
    blk = p // rpp
    inside = blk < table.shape[1]
    page = table.long()[r, blk.clamp(max=table.shape[1] - 1)]
    mapped = inside & (page >= 0)
    addr = torch.where(mapped, page * rpp + p % rpp, 0)
    flat = index_pool.reshape(-1)
    base = (addr // _NATIVE_ROWS) * (_NATIVE_ROWS * _ROW_BYTES)
    i = addr % _NATIVE_ROWS
    d = (base + i * 64)[:, None] + torch.arange(64, device=dev)
    s = (base + _NATIVE_ROWS * 64 + i * 4)[:, None] + torch.arange(4, device=dev)
    rows = torch.cat([flat[d], flat[s]], -1)
    return csa2_unpack_rows.reference(rows, "index", torch.float32), mapped


def _row_requests(plan, n) -> torch.Tensor:
    """Each row's request (-1 for a row no piece covers), from the plan's host groups and descriptors."""
    groups, desc = plan
    d = desc.cpu().long()
    rid = torch.full((n,), -1, dtype=torch.long)
    for first, last, width, keys, p0, p1 in groups:
        if width <= 0 or keys <= 0:
            continue
        starts = [int(x) for x in d[p0:p1, 3]] + [last]
        for i, p in enumerate(range(p0, p1)):
            rid[starts[i] : starts[i + 1]] = int(d[p, 0])
    return rid


class Csa2IndexerSm120(OpWrapper):
    """Per query row the `topk` best compressed positions (int32 `[n, topk]`, ascending, -1 padded), scored group by
    group over packed prefixes with the dense FP4 MQA logits and selected by the exact CUDA radix Top-K.

    `q` is the index query pair `csa2_store_rows` quantized (data int8 `[n, h, 64]`, scales uint8 `[n, h, 4]`) or bf16
    `[n, h, 128]`, `w` `[n, h]` fp32 head weights (already scaled), `visible` int `[n]` each row's visible compressed
    positions (`(pos + 1) // ratio`), `index_pool` the owner's INDEX pages (uint8, 64-row footer pages), `table` its
    GLOBAL page table (int32, `128 // ratio` positions a page), `plan` the step's groups (`csa2_indexer_plan` for a
    context chunk, `csa2_indexer_decode_plan` for a generation step), `max_positions` the pool's position bound.
    `want_cand = (block, blocks)` (the candidate source) also returns its publication `(positions [n, cw], block ids
    [n, cw / 8], counts [n, 1])` int32, `cw = blocks * block` rounded up to 32; `cands` (a candidate consumer) is that
    publication of its source for the same rows. Returns `(picks, publication or None)`. CUDA-graph safe with a
    decode plan."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="context, ratio 2 (layers 2-19): three requests with long and short histories in one group",
            spec=dict(ratio=2, reqs=((3000, 300), (200, 120), (0, 50))),
        ),
        Cell(
            why="context, ratio 1: a 2048-row chunk after 24k positions (a ~26k-token prompt's last chunk)",
            spec=dict(ratio=1, reqs=((24000, 2048),)),
        ),
        Cell(
            why="context, ratio 1: a 2500-row chunk split into pieces by a small logits budget, an unmapped page",
            spec=dict(ratio=1, reqs=((1000, 2500),), budget=1 << 20, hole=True),
        ),
        Cell(
            why="context, the candidate source (layer 20, 8-position blocks, 2048 blocks) and its consumer (layer 24)",
            spec=dict(ratio=1, reqs=((20000, 300), (60, 90)), cand=True),
        ),
        Cell(
            why="decode graph form, ratio 2: four requests, one row each, every piece the position bound wide",
            spec=dict(ratio=2, reqs=((5000, 1), (0, 1), (300, 1), (7000, 1)), decode=True),
        ),
        Cell(
            why="decode graph form at 128 rows, ratio 1: the candidate source and its consumer",
            spec=dict(
                ratio=1, reqs=tuple((40 + 61 * i, 1) for i in range(128)), decode=True, cand=True
            ),
        ),
    )
    note = """
    The logits kernel accumulates in its own order, so picks agree with the dense fp32 reference up to ties at the
    k-th score (the test gates the share of agreeing picks); the unreachable (-1) picks and the candidate counts agree
    exactly.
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
        cands: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> tuple:
        groups, desc = plan
        data, scale = pack_queries(q)
        n, heads = data.shape[:2]
        dev = w.device
        hp = next(h for h in _HEADS if h >= heads)
        ww = w.float().contiguous()
        if hp != heads:  # zero weights make the padded heads exact no-ops
            data = F.pad(data, (0, 0, 0, hp - heads))
            scale = F.pad(scale, (0, hp - heads))
            ww = F.pad(ww, (0, hp - heads))
        pages = index_pool.view(-1, _NATIVE_ROWS, 1, _ROW_BYTES)
        if table.dtype != torch.int32 or table.stride(-1) != 1:
            table = table.to(torch.int32).contiguous()
        vis = visible.contiguous()
        out = torch.full((n, topk), -1, dtype=torch.int32, device=dev)
        pub = None
        if want_cand is not None:
            block, nblocks = want_cand
            cw = -(-(nblocks * block) // (4 * _SPARSE_BLOCK)) * 4 * _SPARSE_BLOCK
            pub = (
                torch.full((n, cw), -1, dtype=torch.int32, device=dev),
                torch.zeros(n, cw // _SPARSE_BLOCK, dtype=torch.int32, device=dev),
                torch.zeros(n, 1, dtype=torch.int32, device=dev),
            )
        for group in groups:
            if (
                group[2] > 0 and group[3] > 0
            ):  # rows without a visible key keep -1 (and publish nothing)
                _run_group(
                    group, desc, data, scale, ww, vis, pages, table, ratio, topk,
                    max_positions, out, pub, want_cand, cands,
                )  # fmt: skip
        return out, pub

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
        cands=None,
    ) -> tuple:
        """Dense fp32 scores `sum_h w[h] relu(q[h] . k)` of every row over its request's positions below
        `min(visible, max_positions)` (unmapped pages -inf), then per mode:

        - the best `topk` finite positions ascending, -1 padded;
        - candidate source: also the block maxima over `block` positions (-inf without a mapped position, the newest
          visible block forced in), the best `blocks` finite blocks ascending, expanded to their visible positions;
          block ids are the selected blocks ascending padded with the last one, counts the published positions;
        - consumer: the candidate positions' scores (-inf at or past the visible length), all of the leading `counts`
          when they are at most `topk`, else the best `topk`, mapped to positions ascending.

        The plan's descriptors give each row's request."""
        qf = _dequant_queries(q)
        n, dev = qf.shape[0], qf.device
        rid = _row_requests(plan, n)
        out = torch.full((n, topk), -1, dtype=torch.int32, device=dev)
        pub = None
        if want_cand is not None:
            block, nblocks = want_cand
            cw = -(-(nblocks * block) // (4 * _SPARSE_BLOCK)) * 4 * _SPARSE_BLOCK
            pub = (
                torch.full((n, cw), -1, dtype=torch.int32, device=dev),
                torch.zeros(n, cw // _SPARSE_BLOCK, dtype=torch.int32, device=dev),
                torch.zeros(n, 1, dtype=torch.int32, device=dev),
            )
        lens = visible.long().clamp(max=max_positions).cpu()
        for r in sorted(set(rid.tolist()) - {-1}):
            idx = (rid == r).nonzero().view(-1)
            span = int(lens[idx].max())
            if span == 0:
                continue
            keys, mapped = _request_keys(index_pool, table, r, span, ratio)
            rows = idx.to(dev)
            # in blocks of 64 rows: the [rows, heads, span] fp32 products of a long prefix would not fit
            s = torch.cat(
                [
                    (
                        torch.einsum("nhd,kd->nhk", qf[b], keys).relu() * w[b].float().unsqueeze(-1)
                    ).sum(1)
                    for b in rows.split(64)
                ]
            )
            cols = torch.arange(span, device=dev)
            seen = cols[None, :] < lens[idx].to(dev)[:, None]
            s = s.masked_fill(~(seen & mapped[None, :]), float("-inf"))
            for j, t in enumerate(idx.tolist()):
                length = int(lens[t])
                row = s[j, :length]
                if want_cand is not None:
                    _ref_candidates(row, length, want_cand, [x[t] for x in pub])
                if cands is None:
                    top = row.topk(min(topk, length))
                    pick = top.indices[top.values > float("-inf")].sort().values
                else:
                    pos_c = cands[0][t].long()
                    cnt = int(cands[2][t].reshape(-1)[0])
                    pos_c = pos_c[:cnt]
                    sc = torch.where(
                        (pos_c >= 0) & (pos_c < length),
                        row[pos_c.clamp(0, max(length - 1, 0))],
                        torch.tensor(float("-inf"), device=dev),
                    )
                    chosen = (
                        sc.topk(min(topk, cnt)).indices
                        if cnt > topk
                        else torch.arange(cnt, device=dev)
                    )
                    pick = pos_c[chosen].sort().values
                out[t, : pick.numel()] = pick.int()
        return out, pub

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
        cands=None,
    ) -> None:
        if isinstance(q, tuple):
            data, scales = q
            assert (
                data.dtype in (torch.int8, torch.uint8) and data.dim() == 3 and data.shape[2] == 64
            ), "packed index queries: int8 [n, h, 64] E2M1 data"
            assert scales.numel() == data.shape[0] * data.shape[1] * 4, (
                "four UE8M0 scale bytes per head"
            )
            n, heads = data.shape[:2]
        else:
            assert q.dtype == torch.bfloat16 and q.dim() == 3 and q.shape[2] == 128, (
                "bf16 [n, h, 128] queries"
            )
            n, heads = q.shape[:2]
        assert heads <= 64 and w.shape == (n, heads), "head weights [n, h], at most 64 heads"
        assert visible.shape == (n,) and visible.dtype in (torch.int32, torch.int64), (
            "visible lengths int [n]"
        )
        assert ratio in (1, 2), (
            "a GLOBAL page is 128 // ratio positions in whole 64-row index pages"
        )
        assert (
            index_pool.dtype == torch.uint8
            and index_pool.numel() % (_NATIVE_ROWS * _ROW_BYTES) == 0
        ), "the owner's INDEX pool in whole 64-row footer pages"
        assert index_pool.data_ptr() % 16 == 0, "the prefix gather reads 16-byte aligned pages"
        assert table.dim() == 2 and not table.dtype.is_floating_point, (
            "int32 [requests, pages] page table"
        )
        groups, desc = plan
        assert (
            desc.dtype == torch.int32
            and desc.dim() == 2
            and desc.shape[1] == 5
            and desc.is_contiguous()
        ), (
            "plan: the groups and int32 [pieces, 5] descriptors of csa2_indexer_plan / csa2_indexer_decode_plan"
        )
        assert all(g[1] <= n and g[5] <= desc.shape[0] for g in groups), (
            "the plan covers this step's rows"
        )
        assert max_positions > 0 and 0 < topk <= 2048
        assert want_cand is None or cands is None, (
            "the candidate source publishes, a consumer reads"
        )
        if cands is not None:
            pos_c, ids, counts = cands
            assert pos_c.dtype == torch.int32 and pos_c.dim() == 2 and pos_c.shape[0] == n, (
                "candidate positions int32 [n, cw]"
            )
            assert pos_c.shape[1] <= 65536 and pos_c.stride(1) == 1, (
                "the mapped selection reads at most 64K columns"
            )
            assert counts.dtype == torch.int32 and counts.numel() == n and counts.is_contiguous()


csa2_indexer_sm120 = Csa2IndexerSm120()


def _ref_candidates(row, length, want_cand, outs) -> None:
    """The candidate source's publication of one row of `length` scored positions (`Csa2IndexerSm120.reference`),
    written into `outs`."""
    block, nblocks = want_cand
    positions, ids, count = outs
    if length == 0:
        return
    nb = -(-length // block)
    padded = F.pad(row, (0, nb * block - length), value=float("-inf"))
    bmax = padded.view(nb, block).amax(-1)
    bmax[nb - 1] = float("inf")  # the newest visible block is always published
    finite = int((bmax > float("-inf")).sum())
    top = bmax.topk(min(nblocks, finite)).indices.sort().values
    pos = (top[:, None] * block + torch.arange(block, device=row.device)).flatten()
    pos = torch.where(pos < length, pos, -1)
    live = pos[pos >= 0]
    positions[: live.numel()] = live.int()
    count[0] = live.numel()
    if top.numel():
        ids[: top.numel()] = top.int()
        ids[top.numel() :] = int(top[-1])
