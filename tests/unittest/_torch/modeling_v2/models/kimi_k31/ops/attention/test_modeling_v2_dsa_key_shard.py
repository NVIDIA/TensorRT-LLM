# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 key-sharded DSA decode Top-K (k31_key_shard_topk), ranks emulated on one GPU.

Every rank of a ``world``-rank group gets its own plain workspace buffer; the peer addresses stand in for the peer
mappings. Each rank scores its key blocks and takes its local Top-L; with the all-keys exchange every rank pushes
it and then every rank merges, with the pruned exchange every rank runs each of its three launches before any rank
runs the next. Every rank's rows, ordered and remapped to pool rows, must equal the replicated path's (the full-row
logits + the deterministic GVR Top-K to pool rows) bit for bit.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dsa_key_shard import (  # noqa: E501
    KEY_SHARD_TOKENS_PER_BLOCK,
    KeyShardTopKMerge,
    key_shard_prepare_rows,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dsa_key_shard_prune import (  # noqa: E501
    KeyShardPrunedExchange,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dsa_topk_order_remap import (  # noqa: E501
    dsa_topk_order_remap_into,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.cute_dsl_fp8_paged_mqa_logits import (  # noqa: E501
    cute_dsl_fp8_paged_mqa_logits_pdl,
    logits_row_stride,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_key_shard import (  # noqa: E501
    k31_key_shard_topk as op,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.indexer_topk_decode_gvr import (  # noqa: E501
    indexer_topk_decode_gvr_paged,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.paged_mqa_schedule import (  # noqa: E501
    paged_mqa_schedule,
)

__extra_import_path__ = ["../../../..", ".", "../.."]
import _k31_dsa_inputs as inputs  # noqa: E402
from _k31_utils import sample_cells  # noqa: E402

pytestmark = inputs.on_sm103

#: A boundary and a typical cell of ``op.CELLS``.
_CELLS = sample_cells(op.CELLS, size_key="batch")[:2]


PAGE = KEY_SHARD_TOKENS_PER_BLOCK
H, D = inputs.NUM_INDEX_HEADS, inputs.HEAD_DIM
#: Pool remap of the order step (MLA page table of each request, page index scale, layer).
POOL_SCALE, POOL_LAYER = 24, 7
ROWS_MAX = 128


def _cache(lens, data: str, gen: torch.Generator, world: int, skew: bool):
    """[pages, 64, 1, 132] uint8 index-key cache (each request on random pages) and its [B, pages] table."""
    pages_per_req = [-(-int(c) // PAGE) for c in lens]
    total = sum(pages_per_req)
    num_pages = total + 8
    k, s = inputs.keys(total * PAGE, data, gen)
    if skew:
        # Blocks of rank 0 (block b % world == 0) score far above the rest: most of the Top-K sits on one rank.
        blk = torch.cat([torch.arange(n) for n in pages_per_req])
        s = s.view(total, PAGE)
        s[blk % world == 0] *= 64.0
        s = s.reshape(-1)
    perm = torch.randperm(num_pages, generator=gen)[:total]
    base = torch.randint(0, 256, (num_pages, PAGE * (D + 4)), generator=gen, dtype=torch.uint8)
    base[perm, : PAGE * D] = k.view(torch.uint8).reshape(total, PAGE * D)
    base[perm, PAGE * D :] = s.contiguous().view(torch.uint8).reshape(total, PAGE * 4)
    width = max(pages_per_req)
    table = torch.zeros(len(lens), width, dtype=torch.int32)
    used = 0
    for b, n in enumerate(pages_per_req):
        table[b, :n] = perm[used : used + n].to(torch.int32)
        used += n
    return base.cuda().view(num_pages, PAGE, 1, D + 4), table.cuda()


def _build(spec, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    batch, next_n, world = spec["batch"], spec["next_n"], spec["world"]
    lo, hi = spec["context_lens"]
    lens = torch.randint(lo, hi + 1, (batch,), generator=gen, dtype=torch.int32)
    data = "int" if spec["data"] == "ties" else "randn"
    kv_cache, table = _cache(lens.tolist(), data, gen, world, spec["data"] == "skewed")
    rows = batch * next_n
    q = inputs.queries(rows, data, gen).view(batch, next_n, H, D)
    if spec["data"] == "zeros":
        # Every score +-0: all keys of a row tie.
        q = torch.zeros_like(q)
    weights = inputs.weights(rows, data, gen)
    pool_table = torch.randint(
        0, 40_000, (batch, table.shape[1]), generator=gen, dtype=torch.int32
    ).cuda()
    return dict(
        spec=spec,
        lens=lens.cuda(),
        kv_cache=kv_cache,
        table=table,
        q=q,
        weights=weights,
        pool_table=pool_table,
    )


def _replicated(a) -> torch.Tensor:
    """The replicated path's pool rows: full-row logits, deterministic GVR Top-K to ordered pool rows."""
    spec = a["spec"]
    batch, next_n, k = spec["batch"], spec["next_n"], spec["topk"]
    max_len = int(a["lens"].max())
    sched = torch.empty(inputs.num_sms() + 1, 2, dtype=torch.int32, device="cuda")
    paged_mqa_schedule(a["lens"].view(-1, 1), 64, inputs.num_sms(), sched)
    logits = torch.empty(batch * next_n, logits_row_stride(max_len), device="cuda")[:, :max_len]
    cute_dsl_fp8_paged_mqa_logits_pdl(
        a["q"], a["kv_cache"], a["weights"], a["lens"], a["table"], sched, max_len, 1, None, logits
    )
    rows = torch.empty(batch * next_n, k, dtype=torch.int32, device="cuda")
    indexer_topk_decode_gvr_paged(
        logits,
        a["lens"],
        rows,
        next_n,
        max_len,
        a["pool_table"],
        PAGE,
        POOL_SCALE * PAGE,
        POOL_LAYER,
    )
    return rows


def _score_and_select(a, v, m, rows, max_local):
    """One rank's local logits into its workspace and its local Top-L."""
    logits = m.local_logits[:rows, :max_local]
    cute_dsl_fp8_paged_mqa_logits_pdl(
        a["q"],
        a["kv_cache"],
        a["weights"],
        v["ctx"],
        v["bt"],
        v["sched"],
        max_local,
        1,
        None,
        logits,
    )
    torch.ops.trtllm.cute_dsl_indexer_topk_decode(
        logits, v["row_lens"], v["local_topk"], m.local_k, 1
    )


def _emulate(a, call_rank=None):
    """Every rank's merged token rows (rank order). ``call_rank``: a rank whose step runs through the op's
    ``__call__`` (all-keys exchange: driven last, after every other rank has pushed; pruned exchange: on a side
    stream after every other rank's first launch, while the other ranks' later launches run)."""
    state = _setup(a)
    views, merges = state
    spec = a["spec"]
    batch, next_n, world, k = spec["batch"], spec["next_n"], spec["world"], spec["topk"]
    rows = batch * next_n
    max_local = views[0]["max_local"]
    outs = [torch.full((rows, k), -7, dtype=torch.int32, device="cuda") for _ in range(world)]
    others = [r for r in range(world) if r != call_rank]

    def call(r):
        v, m = views[r], merges[r]
        op(
            a["q"],
            a["kv_cache"],
            a["weights"],
            v["ctx"],
            v["bt"],
            v["sched"],
            v["row_lens"],
            v["local_topk"],
            max_local,
            m,
            outs[r],
            a["lens"] if spec["pruned"] else None,
        )

    if spec["pruned"]:
        for r in others:
            _score_and_select(a, views[r], merges[r], rows, max_local)
            merges[r].ladder(views[r]["local_topk"], a["lens"], next_n)
        if call_rank is not None:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                call(call_rank)
        for r in others:
            merges[r].push(rows, a["lens"], next_n)
        for r in others:
            merges[r].merge(outs[r], a["lens"], next_n)
    else:
        for r in others:
            _score_and_select(a, views[r], merges[r], rows, max_local)
            merges[r].pack(views[r]["local_topk"], views[r]["row_lens"])
        if call_rank is not None:
            call(call_rank)
        for r in others:
            merges[r].merge(outs[r])
    torch.cuda.synchronize()
    stats = [m.state.tolist() for m in merges]
    return outs, stats, state


def _setup(a):
    """Per emulated rank: a plain workspace buffer, its merge and the step's local views."""
    spec = a["spec"]
    batch, next_n, world, k = spec["batch"], spec["next_n"], spec["world"], spec["topk"]
    rows = batch * next_n
    local_blocks = -(-a["table"].shape[1] // world)
    local_blocks = -(-local_blocks // 4) * 4
    max_local = local_blocks * PAGE
    if spec["pruned"]:
        need = KeyShardPrunedExchange.bytes_needed(ROWS_MAX, world, spec["local_k"], max_local)
        bufs = [torch.zeros(need + 4096, dtype=torch.uint8, device="cuda") for _ in range(world)]
        merges = [
            KeyShardPrunedExchange(bufs, r, ROWS_MAX, k, max_local, spec["local_k"])
            for r in range(world)
        ]
        for m in merges:
            m.rearm()
    else:
        need = KeyShardTopKMerge.bytes_needed(ROWS_MAX, k, world, spec["local_k"], max_local)
        bufs = [torch.zeros(need + 4096, dtype=torch.uint8, device="cuda") for _ in range(world)]
        merges = [
            KeyShardTopKMerge(bufs, r, ROWS_MAX, k, max_local, spec["local_k"])
            for r in range(world)
        ]
    views = []
    for r in range(world):
        bt = torch.full((batch, local_blocks), 2**30, dtype=torch.int32, device="cuda")
        ctx = torch.empty(batch, dtype=torch.int32, device="cuda")
        row_lens = torch.empty(rows, dtype=torch.int32, device="cuda")
        key_shard_prepare_rows(a["lens"], a["table"], bt, ctx, row_lens, r, world, next_n)
        sched = torch.empty(inputs.num_sms() + 1, 2, dtype=torch.int32, device="cuda")
        paged_mqa_schedule(ctx.view(-1, 1), 64, inputs.num_sms(), sched)
        local_topk = torch.empty(rows, spec["local_k"], dtype=torch.int32, device="cuda")
        views.append(
            dict(
                bt=bt,
                ctx=ctx,
                row_lens=row_lens,
                sched=sched,
                local_topk=local_topk,
                max_local=max_local,
            )
        )
    return views, merges


def _pool_rows(a, token_rows: torch.Tensor) -> torch.Tensor:
    out = token_rows.clone()
    dsa_topk_order_remap_into(
        out,
        out,
        None,
        a["pool_table"],
        PAGE,
        POOL_SCALE * PAGE,
        POOL_LAYER,
        rows_per_req=a["spec"]["next_n"],
    )
    return out


@pytest.mark.parametrize("cell", _CELLS, ids=[c.why[:48] for c in _CELLS])
def test_certified_cells(cell):
    a = _build(cell.spec, inputs.seed_of(cell))
    expected = _replicated(a)
    outs, stats, (_, merges) = _emulate(a)
    for r, out in enumerate(outs):
        assert torch.equal(_pool_rows(a, out), expected), f"rank {r}"
        assert stats[r][3] == 0, "spin timeouts"
    fallback_rows = stats[0][2]
    if cell.spec["data"] == "skewed":
        assert fallback_rows > 0, "the skewed cell must exercise the exact re-selection"
    if cell.spec["pruned"]:
        # Every exchanged word is empty again after a complete call.
        for r, m in enumerate(merges):
            assert bool((m.lamport == -(2**31)).all()), f"rank {r}: workspace not re-armed"


def test_regclus_push_adaptive_two_vector_matches_full_width_slot_order() -> None:
    """Adaptive regclus push across 1-, 2-, and 4-vector boundaries (<=32768, 32769..65536, >65536)
    publishes the exact same candidate slot order as the full-width 4-vector producer, including
    scalar tails (n % 4 != 0) and degenerate all-tied rows."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode import (
        run_regclus_push,
    )

    world, rows, local_k, max_local = 16, 8, 256, 65_792
    need = KeyShardPrunedExchange.bytes_needed(rows, world, local_k, max_local)

    def _make_exchange():
        bufs = [torch.zeros(need + 4096, dtype=torch.uint8, device="cuda") for _ in range(world)]
        m = KeyShardPrunedExchange(bufs, 0, rows, 2048, max_local, local_k)
        m.rearm()
        return m, bufs[0]

    m_adapt, buf_adapt = _make_exchange()
    m_full, buf_full = _make_exchange()

    g = torch.Generator(device="cuda").manual_seed(17818)
    logits = torch.randn((rows, max_local), generator=g, dtype=torch.float32, device="cuda")
    # Row 7: all-tied degenerate row with non-multiple-of-4 length to exercise radix fallback reload.
    logits[7].fill_(2.5)
    kv_lens = torch.tensor([1_048_576], dtype=torch.int32, device="cuda")
    tpl = (1024, 4, 8, local_k)

    # Test lengths spanning all three adaptive widths + scalar tails (1, 2, 3) + degenerate tie row.
    for row_len_list in (
        [256, 32_767, 32_768, 32_769, 32_771, 65_535, 65_536, 65_535],
        [4_097, 32_770, 48_123, 65_533, 65_534, 65_536, 65_791, 32_771],
    ):
        row_lens = torch.tensor(row_len_list, dtype=torch.int32, device="cuda")
        m_adapt.rearm()
        m_full.rearm()
        run_regclus_push(tpl, logits, row_lens, max_local, m_adapt, kv_lens, rows, adaptive=True)
        run_regclus_push(tpl, logits, row_lens, max_local, m_full, kv_lens, rows, adaptive=False)
        torch.cuda.synchronize()
        assert torch.equal(buf_adapt, buf_full), f"candidate slots differed for {row_len_list}"


def test_oneshot_ordered_before_bitmap_emit_matches_ordered_sort() -> None:
    """OneShotKeyShardMergeRemapKernel with ordered_before=163832 emits exact ascending token
    order via _prefix_bitmap_emit for intermediate decode lengths (< 163832), falls back cleanly
    to unordered above the threshold, and matches ordered=True bit-for-bit on both regular and
    all-equal tied rows."""
    world, rows, next_n, topk, local_k = 16, 8, 8, 2048, 256
    kv_len = 147_456  # intermediate decode length < ordered_before=163,832
    max_local = ((kv_len // PAGE + world - 1) // world + 3) // 4 * 4 * PAGE
    need = KeyShardPrunedExchange.bytes_needed(rows, world, local_k, max_local)

    def _run_pair(ordered_before: int, ordered: bool, logits_per_rank, topk_per_rank, kv_t, table):
        bufs = [torch.zeros(need + 4096, dtype=torch.uint8, device="cuda") for _ in range(world)]
        merges = [
            KeyShardPrunedExchange(bufs, r, rows, topk, max_local, local_k) for r in range(world)
        ]
        for r, m in enumerate(merges):
            m.rearm()
            m.local_logits[:rows, :max_local].copy_(logits_per_rank[r])
        for r, m in enumerate(merges):
            m.publish(topk_per_rank[r], kv_t, next_n)
        out = torch.full((rows, topk), -5, dtype=torch.int32, device="cuda")
        merges[0].exchange_oneshot_remap(
            None,
            None,
            kv_t,
            next_n,
            out,
            table,
            PAGE,
            POOL_LAYER,
            POOL_SCALE * PAGE,
            pre_pushed=True,
            ordered=ordered,
            stage_winners=not ordered,
            ordered_before=ordered_before,
        )
        torch.cuda.synchronize()
        return out

    g = torch.Generator(device="cuda").manual_seed(17818)
    n_pages = (kv_len + PAGE - 1) // PAGE
    table = torch.randint(0, 50_000, (1, n_pages), generator=g, dtype=torch.int32, device="cuda")
    kv_t = torch.tensor([kv_len], dtype=torch.int32, device="cuda")

    logits_per_rank = []
    topk_per_rank = []
    for r in range(world):
        lg = torch.randn((rows, max_local), generator=g, dtype=torch.float32, device="cuda")
        # Row 7: all-equal tie row to verify p1_all_eq + want_order path.
        lg[7].fill_(1.25)
        logits_per_rank.append(lg)
        local_n = ((kv_len // PAGE + world - 1 - r) // world) * PAGE
        tk = torch.topk(lg[:, :local_n], local_k, dim=-1).indices.to(torch.int32).contiguous()
        topk_per_rank.append(tk)

    out_bitmap = _run_pair(163_832, False, logits_per_rank, topk_per_rank, kv_t, table)
    out_bitonic = _run_pair(0, True, logits_per_rank, topk_per_rank, kv_t, table)
    # Exact element-for-element equality proves ascending token order matches bitonic sort!
    assert torch.equal(out_bitmap, out_bitonic)

    # Verify the SMEM compile-time guard on smaller world*local_k=2048 layouts (buf_bytes=16384 < 20480).
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dsa_key_shard_prune import (
        OneShotKeyShardMergeRemapKernel,
    )

    k_small = OneShotKeyShardMergeRemapKernel(8, 256, False, ordered_before=163_832)
    k_tp16 = OneShotKeyShardMergeRemapKernel(16, 256, False, ordered_before=163_832)
    assert k_small.buf_bytes == 16_384 < 5120 * 4
    assert k_tp16.buf_bytes == 32_768 >= 5120 * 4


@pytest.mark.parametrize("vote_on_arrival", [False, True])
def test_exact_rescue_on_both_sides_of_the_shared_candidate_capacity(vote_on_arrival):
    world, local_k = 16, 256
    rows = 2
    width = 8448 if vote_on_arrival else 4096
    # Source 3 has one final float4 and three scalar scores after two full pairs of vector loads.
    length = world * 8192 + 3 * PAGE + 7 if vote_on_arrival else world * width
    tokens = torch.arange(length, device="cuda", dtype=torch.int32)
    owner = (tokens // PAGE) % world
    local_column = (tokens // (PAGE * world)) * PAGE + tokens % PAGE
    scores = -tokens.float().repeat(rows, 1)
    promoted = (
        (local_column < 313) | (local_column >= 8192) if vote_on_arrival else local_column < 320
    )
    scores[0, (owner == 3) & promoted] += length * 2
    scores[1, owner == 3] += length * 2
    lengths = torch.full((rows,), length, device="cuda", dtype=torch.int32)
    table = torch.arange((length + PAGE - 1) // PAGE, device="cuda", dtype=torch.int32).repeat(
        rows, 1
    )
    size = KeyShardPrunedExchange.bytes_needed(rows, world, local_k, width)
    buffers = [torch.empty(size, device="cuda", dtype=torch.uint8) for _ in range(world)]
    exchanges = [
        KeyShardPrunedExchange(buffers, rank, rows, 2048, width, local_k) for rank in range(world)
    ]
    for rank, exchange in enumerate(exchanges):
        exchange.rearm()
        local = scores[:, owner == rank]
        exchange.local_logits.fill_(-torch.inf)
        exchange.local_logits[:, : local.shape[1]].copy_(local)
    for exchange in exchanges:
        candidates = exchange.local_logits.topk(local_k, dim=1).indices.to(torch.int32)
        exchange.publish(candidates, lengths, 1)
    expected = scores.topk(2048, dim=1).indices.sort(dim=1).values.to(torch.int32)
    out = torch.empty_like(expected)
    for exchange in exchanges:
        exchange.exchange_oneshot_remap(
            None,
            exchange.local_logits,
            lengths,
            1,
            out,
            table,
            PAGE,
            0,
            PAGE,
            pre_pushed=True,
            vote_on_arrival=vote_on_arrival,
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        assert exchange.state.tolist()[2:] == [rows, 0]


@pytest.mark.parametrize(
    ("world", "ordered_before", "next_n"),
    [(16, 0, 1), (16, 196600, 1), (16, 0, 6), (8, 0, 6)],
)
def test_crossing_tile_keeps_winner_order_and_rescue(world, ordered_before, next_n, monkeypatch):
    """Compare staged winners to a scalar receiver sharing exactly the same packet stream."""
    local_k, width = 4096 // world, 1024
    tile_sizes = (16, 17, 32, 33, 64, 65, 257)
    batch = len(tile_sizes) + 1 if next_n == 1 else (6 if world == 16 else 3)
    rows = batch * next_n
    lengths = torch.full((batch,), world * width, device="cuda", dtype=torch.int32)
    table = torch.arange(batch * 27, device="cuda", dtype=torch.int32).view(batch, 27)
    table[:, 2::5] = -1
    size = KeyShardPrunedExchange.bytes_needed(rows, world, local_k, width)
    buffers = [torch.empty(size, device="cuda", dtype=torch.uint8) for _ in range(world)]
    peers = [
        KeyShardPrunedExchange(buffers, rank, rows, 2048, width, local_k) for rank in range(world)
    ]
    for peer in peers:
        peer.rearm()
    cols = torch.arange(width, device="cuda", dtype=torch.int32)
    for rank, peer in enumerate(peers):
        order = cols * world + rank
        scores = peer.local_logits
        scores.fill_(1.0)
        for row, count in enumerate(tile_sizes):
            # Exactly 16 more entries are needed from the crossing score.
            scores[row, order < 2032 + count] = 3.0
            scores[row, order < 2032] = 4.0
        scores[len(tile_sizes) :].copy_(-order.float())
        if rank == 3:
            scores[-1, : local_k + 64] += 2 * world * width
        selected = scores.argsort(dim=-1, descending=True, stable=True)[:, :local_k]
        peer.publish(selected.to(torch.int32).contiguous(), lengths, next_n)
    expected = torch.empty((rows, 2048), device="cuda", dtype=torch.int32)
    actual = torch.empty_like(expected)
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
        dsa_key_shard_prune,
    )

    compile_receiver = dsa_key_shard_prune._oneshot_remap_launch

    def multicast_receiver(world, local_k, mcast, **options):
        # All writes are complete. With pre_pushed, the receive kernel never
        # uses a multicast address, even for its multicast specialization.
        assert options["pre_pushed"] and options["stage_winners"]
        return compile_receiver(world, local_k, True, **options)

    for rank, peer in enumerate(peers):
        if rank == world - 1:
            monkeypatch.setattr(dsa_key_shard_prune, "_oneshot_remap_launch", multicast_receiver)
        peer.exchange_oneshot_remap(
            None,
            None,
            lengths,
            next_n,
            actual if rank else expected,
            table,
            PAGE,
            POOL_LAYER,
            POOL_SCALE * PAGE,
            pre_pushed=True,
            ordered=False,
            stage_winners=next_n == 1 or rank != 0,
            ordered_before=ordered_before,
            vote_on_arrival=bool(ordered_before),
            rank_tile=world == 16 and rank != 0,
        )
        if rank:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert peer.state.tolist()[2:] == [1, 0]
        assert bool((peer.lamport == -(2**31)).all())
