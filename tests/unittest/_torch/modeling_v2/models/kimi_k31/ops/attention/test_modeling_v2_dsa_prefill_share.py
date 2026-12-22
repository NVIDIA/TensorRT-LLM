# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of the Kimi K3.1 DSA indexer prefill share across attention-DP ranks (dsa_prefill_share): the rows a rank
scores for a shared chunk are bit for bit the rows the owner writes alone, with FP8 and FP4 index keys, through the
all-gather packing as well.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dsa_prefill_share as share

__extra_import_path__ = ["../../../..", ".", "../.."]
import _k31_dsa_inputs as inputs  # noqa: E402
from _k31_utils import on_sm


def _indexer(key_dtype: str):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dsa_indexer
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_params import (
        K31DSAParams,
    )

    params = K31DSAParams(
        index_n_heads=32, index_head_dim=128, index_topk=2048, indexer_k_dtype=key_dtype
    )
    # forward_prepared runs on prequantized inputs: the projection weights stay unused.
    mla = SimpleNamespace(hidden_size=128, q_lora_rank=128)
    indexer = dsa_indexer.K31Indexer(mla, params, torch.bfloat16)
    indexer._k31_perf = True
    return indexer


@pytest.mark.cpu_only
def test_shard_query_tiles_preserve_owners() -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_indexer import (
        shard_query_tiles,
    )

    # A 256-query limit, two full tiles, a partial tile and a separate short owner.
    keys = (1 << 20) - 256
    tiles = [(0, 513, None), (513, 814, 500), (814, 819, None)]
    assert list(shard_query_tiles(iter(tiles), keys)) == [
        (0, 256, 513),
        (256, 512, 513),
        (512, 513, 513),
        (513, 769, 500),
        (769, 814, 500),
        (814, 819, None),
    ]
    assert list(shard_query_tiles(iter(tiles), 8192)) == tiles
    # GVR plans the last slab independently of the first 32K rows.
    large = list(shard_query_tiles(iter([(0, 32_775, None)]), keys))
    assert large[-2:] == [(32_512, 32_768, 32_768), (32_768, 32_775, 7)]


def _scale_words(count: int, gen: torch.Generator) -> torch.Tensor:
    """int32 [count]: four packed UE8M0 exponents (2^-9 .. 2^3) per word."""
    e = torch.randint(118, 131, (count, 4), generator=gen, dtype=torch.int64)
    w = e[:, 0] | (e[:, 1] << 8) | (e[:, 2] << 16) | (e[:, 3] << 24)
    return torch.where(w >= 2**31, w - 2**32, w).to(torch.int32)


def _fp4_inputs(rows: int, num_keys: int, gen: torch.Generator):
    """``(q, q_scale, k, k_scale)``: FP4 queries int8 [rows, 32, 64] (two E2M1 codes a byte) with their packed per-32
    scale words int32 [rows, 32, 1], and FP4 keys as the paged gather returns them, [keys, 64] bytes viewed as E4M3
    and [keys, 1] scale words viewed as fp32."""
    q = torch.randint(
        -128, 128, (rows, inputs.NUM_INDEX_HEADS, 64), generator=gen, dtype=torch.int8
    )
    q_scale = _scale_words(rows * inputs.NUM_INDEX_HEADS, gen).view(rows, inputs.NUM_INDEX_HEADS, 1)
    k = torch.randint(-128, 128, (num_keys, 64), generator=gen, dtype=torch.int8)
    k_scale = _scale_words(num_keys, gen).view(torch.float32).view(num_keys, 1)
    return q.cuda(), q_scale.cuda(), k.view(torch.float8_e4m3fn).cuda(), k_scale.cuda()


def _chunk_inputs(key_dtype: str, rows: int, cached: int, gen: torch.Generator):
    """One prefill chunk of ``rows`` new rows over ``cached`` cached keys: ``(q, q_scale, k, k_scale, weights, ks,
    ke, num_keys)``, ``q_scale`` None for FP8 keys."""
    ks, ke, num_keys = inputs.chunk_windows([(cached, rows)])
    if key_dtype == "fp4":
        q, q_scale, k, k_scale = _fp4_inputs(rows, num_keys, gen)
    else:
        q, q_scale = inputs.queries(rows, "randn", gen), None
        k, k_scale = inputs.keys(num_keys, "randn", gen)
        k, k_scale = k.cuda(), k_scale.cuda()
    weights = inputs.weights(rows, "randn", gen)
    return q, q_scale, k, k_scale, weights, ks, ke, num_keys


def _owner_rows(indexer, q, q_scale, k, k_scale, weights, ks, ke, tile: int) -> torch.Tensor:
    """The chunk's Top-K as its owner writes it alone, ``tile`` rows per logits launch."""
    rows = q.shape[0]
    owner = torch.full((rows, 2048), -7, dtype=torch.int32, device="cuda")
    for c0 in range(0, rows, tile):
        c1 = min(c0 + tile, rows)
        indexer.forward_prepared(
            q[c0:c1],
            k,
            k_scale,
            weights[c0:c1],
            ks[c0:c1],
            ke[c0:c1],
            owner[c0:c1],
            q_scale=None if q_scale is None else q_scale[c0:c1],
        )
    return owner


@pytest.fixture(autouse=True)
def _aggregated_server(monkeypatch):
    """No disaggregated worker role, wherever the test runs."""
    monkeypatch.delenv(share._DISAGG_ROLE_ENV, raising=False)


@inputs.on_sm103
@pytest.mark.parametrize(
    "force_oom",
    [
        pytest.param(False, id="tier2-tiles-128-row-pieces"),
        pytest.param(True, marks=on_sm(103), id="logits-oom"),
    ],
)
def test_shared_rows_match_the_owner(monkeypatch, force_oom):
    """Every piece of a long-prefix chunk, scored alone with its owner tile's Top-K plan, equals the owner's own
    rows bit for bit (FP8 index keys, the perf targets' GVR prefill Top-K)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dsa_indexer
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_params import (
        K31DSAParams,
    )

    world, tile, piece_rows = 16, 300, 128
    params = K31DSAParams(
        index_n_heads=32, index_head_dim=128, index_topk=2048, indexer_k_dtype="fp8"
    )
    # forward_prepared runs on prequantized inputs: the projection weights stay unused.
    mla = SimpleNamespace(hidden_size=128, q_lora_rank=128)
    indexer = dsa_indexer.K31Indexer(mla, params, torch.bfloat16)
    indexer._k31_perf = True

    rows, cached = 1024, 40_000
    gen = torch.Generator().manual_seed(1000 * world + tile)

    ks, ke, num_keys = inputs.chunk_windows([(cached, rows)])
    q = inputs.queries(rows, "randn", gen)
    k, k_scale = inputs.keys(num_keys, "randn", gen)
    k, k_scale = k.cuda(), k_scale.cuda()
    weights = inputs.weights(rows, "randn", gen)
    monkeypatch.setattr(dsa_indexer, "_INDEXER_MQA_LOGITS_ELEM_BUDGET", tile * num_keys)
    assert indexer.prefill_q_tile(rows, num_keys) == min(tile, rows)

    owner = torch.full((rows, 2048), -7, dtype=torch.int32, device="cuda")
    for c0 in range(0, rows, tile):
        c1 = min(c0 + tile, rows)
        indexer.forward_prepared(
            q[c0:c1], k, k_scale, weights[c0:c1], ks[c0:c1], ke[c0:c1], owner[c0:c1]
        )
    if force_oom:
        score = dsa_indexer.fp8_mqa_logits
        limit = 0
        attempted = []

        def limited(query, *args):
            attempted.append(query.shape[0])
            if query.shape[0] > limit:
                raise RuntimeError(
                    f"CUDA out of memory. Tried to allocate logits for {query.shape[0]} rows"
                )
            return score(query, *args)

        def score_prefix(count):
            return indexer.forward_prepared(
                q[:count],
                k,
                k_scale,
                weights[:count],
                ks[:count],
                ke[:count],
                torch.empty_like(owner[:count]),
                tier_rows=tile,
            )

        monkeypatch.setattr(dsa_indexer, "fp8_mqa_logits", limited)
        for perf, expected in [(False, [17]), (True, [17, 9, 5, 3])]:
            indexer._k31_perf = perf
            attempted.clear()
            with pytest.raises(RuntimeError, match="logits for 17 rows"):
                score_prefix(17)
            assert attempted == expected
        limit = 4
        attempted.clear()
        with pytest.raises(RuntimeError, match="logits for 32 rows"):
            score_prefix(32)
        assert attempted == [32, 16, 8] + [4] * 7
        attempted.clear()
        assert torch.equal(score_prefix(28), owner[:28])
        assert attempted == [28, 14, 7] + [4] * 7
        limit = 32

    # Every piece on its own (as some rank scores it), written back at its rows.
    shared = torch.full((rows, 2048), -7, dtype=torch.int32, device="cuda")
    for lo, hi, tier in share.chunk_pieces(rows, num_keys, piece_rows):
        out = torch.full((hi - lo, 2048), -7, dtype=torch.int32, device="cuda")
        share.score_piece(indexer, q, k, k_scale, weights, ks, ke, out, lo, hi, tier)
        shared[lo:hi] = out
    assert torch.equal(shared, owner)


@inputs.on_sm103
@pytest.mark.parametrize("key_dtype", ["fp8", "fp4"])
def test_share_round_trip_matches_the_owner(monkeypatch, key_dtype):
    """A taken chunk packed by start_shared_indexer (keys, key scales, queries, weights, row windows and, for FP4
    keys, the queries' scale words) and scored from the gathered bytes by finish_shared_indexer equals the owner's
    rows bit for bit (one rank, the all-gather an identity)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dsa_indexer

    tile, piece_rows, rows, cached = 300, 512, 1024, 40_000
    indexer = _indexer(key_dtype)
    gen = torch.Generator().manual_seed(5)
    q, q_scale, k, k_scale, weights, ks, ke, num_keys = _chunk_inputs(key_dtype, rows, cached, gen)
    monkeypatch.setattr(dsa_indexer, "_INDEXER_MQA_LOGITS_ELEM_BUDGET", tile * num_keys)
    owner = _owner_rows(indexer, q, q_scale, k, k_scale, weights, ks, ke, tile)

    # Queries of the step: two rows of another request ahead of the chunk.
    pad = 2
    step_q = torch.cat([torch.zeros_like(q[:pad]), q])
    step_qs = None if q_scale is None else torch.cat([torch.zeros_like(q_scale[:pad]), q_scale])
    step_w = torch.cat([torch.zeros_like(weights[:pad]), weights])
    chunk = SimpleNamespace(
        token_start=pad,
        token_end=pad + rows,
        k_token_start=0,
        k_token_end=num_keys,
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
    )
    pieces = [
        share.SharePiece(0, lo, hi, tier, 0)
        for lo, hi, tier in share.chunk_pieces(rows, num_keys, piece_rows)
    ]
    plan = share.SharePlan(1, 0, [share.ShareEntry(0, 0, rows, num_keys)], [0], pieces)
    metadata = SimpleNamespace(
        indexer_share_plan=plan, indexer_prefill_chunks=[chunk], mapping=None
    )
    gathered = []

    def gather_keys(start, count):
        gathered.append((start, count))
        return k[start : start + count], k_scale[start : start + count]

    monkeypatch.setattr(share, "allgather_module", lambda t, mapping, dim, sizes: t.clone())
    pending = share.start_shared_indexer(
        indexer, metadata, step_q, step_w, gather_keys, q_scale=step_qs
    )
    assert gathered == [(0, num_keys)]
    assert pending.key_bytes == (64 if key_dtype == "fp4" else 128)
    assert pending.qs_row_bytes == (128 if key_dtype == "fp4" else 0)
    topk = torch.full((pad + rows, 2048), -7, dtype=torch.int32, device="cuda")
    share.finish_shared_indexer(indexer, metadata, pending, topk)
    assert torch.equal(topk[pad:], owner)
    assert (topk[:pad] == -7).all()
    if key_dtype == "fp4":
        with pytest.raises(ValueError, match="packed per-32 scale words"):
            share.start_shared_indexer(indexer, metadata, step_q, step_w, gather_keys)


def _step_metadata(chunks=(), *, skip=False, num_contexts=1, num_ctx_tokens=None, cuda_graph=False):
    """One rank's step as ``local_descriptors`` reads it: prefill chunks of ``(rows, keys)``; ``skip``: its context
    rows skip the indexer (an attention-DP padding dummy or short contexts)."""
    return SimpleNamespace(
        indexer_prefill_chunks=[
            SimpleNamespace(
                token_start=0,
                token_end=rows,
                k_token_start=0,
                k_token_end=keys,
                kv_prefix_len=max(0, keys - rows),
            )
            for rows, keys in chunks
        ]
        or None,
        num_contexts=num_contexts,
        num_ctx_tokens=max(1, sum(r for r, _ in chunks))
        if num_ctx_tokens is None
        else num_ctx_tokens,
        skip_indexer_for_ctx_reqs=skip,
        indexer_prefill_q_split=None,
        is_cuda_graph=cuda_graph,
    )


def _exchange(metadatas):
    """The exchanged descriptor columns of the ranks' steps and each rank's offered chunk indices."""
    descriptors = [share.local_descriptors(m) for m in metadatas]
    columns = [list(c) for c in zip(*(d for d, _ in descriptors))]
    return columns, [chunks for _, chunks in descriptors]


def _canon(plan):
    if plan is None:
        return None
    return (
        [(e.owner, e.slot, e.rows, e.keys) for e in plan.entries],
        [(p.entry, p.lo, p.hi, p.tier, p.rank) for p in plan.pieces],
    )


def _dummy_step(world=32, dummies=(28, 29, 30, 31)):
    """A DEP32 context step: rank 5 at the token cap on a long prefix, the others busy, ``dummies`` padded with the
    one-token attention-DP dummy."""
    return [
        _step_metadata(skip=True, num_ctx_tokens=1)
        if r in dummies
        else _step_metadata([(12288, 812_000)] if r == 5 else [(8000, 86_000)])
        for r in range(world)
    ]


@pytest.mark.cpu_only
def test_skip_ranks_veto_the_share_by_default(monkeypatch):
    """Unset, a rank that skips its context indexer reports itself ineligible and the step shares nothing."""
    monkeypatch.delenv(share._SKIP_TAKERS_ENV, raising=False)
    columns, chunks = _exchange(_dummy_step())
    assert [columns[i][28] for i in range(len(columns))] == [0] * share.num_descriptor_counts()
    assert all(share.build_plan(columns, r, chunks[r]) is None for r in range(32))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "pp_size,capturing,fail",
    [(4, False, False), (4, False, True), (4, True, False), (1, False, False)],
)
def test_shared_input_stream_lifetime(monkeypatch, pp_size, capturing, fail):
    calls = []
    ready = object()
    main = SimpleNamespace(wait_event=lambda event: calls.append(("wait", event)))
    side = SimpleNamespace(wait_stream=lambda stream: calls.append(("reuse", stream)))
    recv = SimpleNamespace(record_stream=lambda stream: calls.append(("record", stream)))
    pending = SimpleNamespace(plan=SimpleNamespace(world=8), recv=recv, done=ready)
    metadata = SimpleNamespace(mapping=SimpleNamespace(pp_size=pp_size), is_cuda_graph=False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: main)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(share, "_side_stream", lambda _: side)

    def score(indexer, meta, inputs, output):
        assert inputs is pending
        calls.append(("read", inputs.recv))
        if fail:
            raise RuntimeError("scoring stopped")

    monkeypatch.setattr(share, "_score_received_chunks", score)
    with pytest.raises(RuntimeError, match="scoring stopped") if fail else nullcontext():
        share.finish_shared_indexer(None, metadata, pending, torch.empty(0))
    if pp_size == 4 and not capturing:
        assert calls == [("wait", ready), ("read", recv), ("reuse", main)]
    else:
        assert calls == [("wait", ready), ("record", main), ("read", recv)]


def _contiguous_lanes(monkeypatch, geometry):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dsa_indexer

    monkeypatch.setenv("TRTLLM_K31_DSA_SHARE_LEVEL", "1")
    monkeypatch.setenv("TRTLLM_K31_DSA_SHARE_MIN_KEYS", "98304")
    monkeypatch.setenv("TRTLLM_K31_DSA_SHARE_MAX_RECV_BYTES", str(1 << 30))
    monkeypatch.setattr(dsa_indexer, "_INDEXER_MQA_LOGITS_ELEM_BUDGET", 1 << 30)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(share, "_stats", lambda: None)
    lanes = []
    for rank, requests in enumerate(geometry):
        lane = _step_metadata(requests, num_contexts=len(requests))
        lane._k31_perf = lane.coalesce_shared_prefill = True
        lane.num_tokens = lane.num_ctx_tokens
        lane.mapping = SimpleNamespace(
            tp_rank=rank,
            tp_size=len(geometry),
            enable_attention_dp=True,
            has_cp_helix=lambda: False,
        )
        lane.kv_cache_manager = SimpleNamespace(
            contiguous_dsa_prefill=True, use_fp4=False, tokens_per_block=64
        )
        lanes.append(lane)
    return lanes


@pytest.mark.cpu_only
@pytest.mark.parametrize("world", (6, 7, 8, 10))
def test_contiguous_prefill_preserves_owner_tiles(monkeypatch, world):
    geometry = (
        ((4198, 103078), (3946, 102954)),
        ((8192, 81152),),
        ((3971, 131715), (4215, 130807)),
        ((3940, 83940), (4203, 84651)),
        ((4533, 127669), (3643, 126907)),
        ((2631, 60039), (2678, 60726), (2880, 61312)),
        ((4235, 114443), (3942, 116070)),
        ((3933, 87069), (4211, 86643)),
        ((4203, 54507), (3964, 53820)),
        ((7624, 46152), (548, 19876)),
    )[:world]
    lanes = _contiguous_lanes(monkeypatch, geometry)

    # Enabling skip takers must not change any assignment when every lane is active.
    def assignments():
        columns, chunks = _exchange(lanes)
        return [_canon(share.build_plan(columns, r, c)) for r, c in enumerate(chunks)]

    monkeypatch.delenv(share._SKIP_TAKERS_ENV, raising=False)
    regular = assignments()
    with monkeypatch.context() as settings:
        settings.setenv(share._SKIP_TAKERS_ENV, "1")
        assert assignments() == regular
    base_columns, _ = _exchange(lanes)
    payload = [[lane.num_tokens for lane in lanes]]

    def exchange():
        descriptors = [share.offer_counts(lane) for lane in lanes]
        assert all(len(d) == share.num_descriptor_counts() for d in descriptors)
        columns = payload + list(map(list, zip(*descriptors)))
        for lane in lanes:
            assert share.take_plan(lane, columns) == payload
        return [lane.indexer_share_plan for lane in lanes]

    def native(lane):
        return share.build_plan(
            base_columns, lane.mapping.tp_rank, lane._share_local_chunks, False, coalesce_fp8=True
        )

    plans = exchange()
    assert plans[0] is not None and plans[0].entries
    for rank, plan in enumerate(plans):
        assert plan.rank == rank
        if world == 10:
            assert (len(plan.pieces), sum(e.rows for e in plan.entries)) == (11, 8192)
        assert plan.entries == plans[0].entries and plan.pieces == plans[0].pieces
        for i, e in enumerate(plan.entries):
            original_rows, _ = geometry[e.owner][lanes[e.owner]._share_local_chunks[e.slot]]
            assert e.row0 + e.rows == original_rows
            tile = share.owner_tile(original_rows, e.keys)
            pieces = [p for p in plan.pieces if p.entry == i]
            assert pieces[0].lo == 0 and pieces[-1].hi == e.rows
            assert all(a.hi == b.lo for a, b in zip(pieces, pieces[1:]))
            for p in pieces:
                tile_start = (e.row0 + p.lo) // tile * tile
                assert e.row0 + p.hi <= tile_start + tile
                assert p.tier == min(tile, original_rows - tile_start)
                assert p.rank != e.owner

    if world != 10:
        return

    for veto_rank, lane in enumerate(lanes):
        del lane.kv_cache_manager.contiguous_dsa_prefill
        fallback = exchange()
        assert all(plan == native(lanes[r]) for r, plan in enumerate(fallback)), veto_rank
        lane.kv_cache_manager.contiguous_dsa_prefill = True

    # A rank can run unsplit prefill without native chunk metadata.
    for missing in (None, []):
        with monkeypatch.context() as m:
            m.setattr(lanes[1], "indexer_prefill_chunks", missing)
            assert not (share.offer_counts(lanes[1])[0] & share._CONTIGUOUS_READY)
            expected, _ = _exchange(lanes)
            plans = exchange()
            for r, plan in enumerate(plans):
                assert plan == share.build_plan(
                    expected, r, lanes[r]._share_local_chunks, False, coalesce_fp8=True
                )
    with monkeypatch.context() as m:
        m.setattr(lanes[1].kv_cache_manager, "tokens_per_block", 32)
        assert all(plan == native(lanes[r]) for r, plan in enumerate(exchange()))

    for limit in ("_CONTIGUOUS_INPUT_LIMIT", "_CONTIGUOUS_OUTPUT_LIMIT"):
        with monkeypatch.context() as m:
            m.setattr(share, limit, 1)
            assert all(plan == native(lanes[r]) for r, plan in enumerate(exchange()))


@pytest.mark.cpu_only
def test_long_suffix_plans_agree_and_keep_selector_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRTLLM_K31_DSA_SHARE_SKIP_TAKERS", "1")
    keys = (706048, 379904, 310016, 258048, 212992, 196608, 182016, 152064, 144000, 128000)
    lanes = _contiguous_lanes(monkeypatch, [[(8192, count)] for count in keys])

    def exchange() -> tuple[list, list]:
        base, chunks = _exchange(lanes)
        descriptors = [share.offer_counts(lane) for lane in lanes]
        columns = [list(c) for c in zip(*descriptors)]
        original, plans = [], []
        for rank, lane in enumerate(lanes):
            assert share.take_plan(lane, columns) == []
            original.append(share.build_plan(base, rank, chunks[rank]))
            plans.append(lane.indexer_share_plan)
        assert all(_canon(plan) == _canon(plans[0]) for plan in plans)
        return original, plans

    for taker in (False, True):
        lanes[-1].skip_indexer_for_ctx_reqs = taker
        original, plans = exchange()
        assert plans[0] is not None and plans[0].pieces != original[0].pieces
        for old, plan in zip(original, plans, strict=True):
            assert (plan.entries, plan.keep_rows, plan.local_chunks) == (
                old.entries,
                old.keep_rows,
                old.local_chunks,
            )
        if taker:
            assert plans[-1].sent_by(9) and not plans[-1].local_chunks

    for boundary in (196607, 196608, 196609, 614400, 614401):
        chunk = lanes[1].indexer_prefill_chunks[0]
        chunk.k_token_end = boundary
        chunk.token_end = lanes[1].num_ctx_tokens = lanes[1].num_tokens = 4096
        chunk.kv_prefix_len = boundary - 4096
        original, plans = exchange()
        plan = plans[0]
        assert plan.entries == original[0].entries
        for i, entry in enumerate(plan.entries):
            rows = entry.rows + entry.row0
            tile = share.owner_tile(rows, entry.keys)
            cursor = 0
            for piece in (p for p in plan.pieces if p.entry == i):
                assert piece.lo == cursor < piece.hi
                start = (entry.row0 + cursor) // tile * tile
                assert piece.tier == min(tile, rows - start)
                assert entry.row0 + piece.hi <= start + piece.tier
                assert piece.rank != entry.owner
                assert (piece.hi - piece.lo) * entry.keys * 4 <= 2 << 30
                cursor = piece.hi
            assert cursor == entry.rows

    # Multiple offered chunks and an unoffered sub-512-row tail on the
    # same lane. A sub-131K offer must keep the scheduled MQA path.
    mixed = (
        [(2022, 45286), (6051, 98979), (64, 92928)],
        [(8100, 127844), (64, 74816)],
        [(1883, 62683), (353, 129505), (159, 646767), (1631, 81247), (4160, 4160)],
        [(1704, 108264), (1313, 151969), (368, 206640), (329, 127817), (4416, 4416)],
        [(7005, 143773), (580, 35716), (576, 69184)],
        [(8192, 224384)],
        [(8192, 98112)],
        [(8192, 35456)],
        [(8192, 43776)],
        [(8192, 74560)],
    )
    for lane, group in zip(lanes, mixed, strict=True):
        vars(lane).update(vars(_step_metadata(group, num_contexts=len(group))))
        lane.num_tokens = lane.num_ctx_tokens
    original, plans = exchange()
    for base, plan in zip(original, plans, strict=True):
        assert (plan.entries, plan.keep_rows, plan.local_chunks) == (
            base.entries,
            base.keep_rows,
            base.local_chunks,
        )
        assert len(plan.pieces) < len(base.pieces)
        for piece in plan.pieces:
            if plan.entries[piece.entry].keys < 131072:
                assert piece.hi - piece.lo >= 32

    with monkeypatch.context() as settings:
        settings.setattr(share, "_CONTIGUOUS_OUTPUT_LIMIT", 1)
        original, plans = exchange()
        assert plans == original

    lanes[3].kv_cache_manager.contiguous_dsa_prefill = False
    original, plans = exchange()
    assert plans == original
    lanes[3].num_contexts = 0
    assert exchange()[1] == [None] * 10


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "raw_role,expected",
    [
        ("context", "context"),
        ("CONTEXT", "context"),
        ("ctx0", "context"),
        ("generation", "generation"),
        ("GENERATION", "generation"),
        ("gen0", "generation"),
        ("coordinator", None),
        (None, None),
    ],
)
def test_disagg_role_normalizes_aliases(monkeypatch, raw_role, expected) -> None:
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "")
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    if raw_role is not None:
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", raw_role)
    assert share.disagg_role() == expected
