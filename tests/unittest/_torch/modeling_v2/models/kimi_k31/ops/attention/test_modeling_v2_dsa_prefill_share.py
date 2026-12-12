# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of the Kimi K3.1 DSA indexer prefill share across attention-DP ranks (dsa_prefill_share): the rows a rank
scores for a shared chunk are bit for bit the rows the owner writes alone, with FP8 and FP4 index keys, through the
all-gather packing as well.
"""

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
def test_fp4_shared_rows_match_the_owner(monkeypatch):
    """With FP4 index keys every piece, scored alone with its rows of the queries' scale words, equals the owner's
    own rows bit for bit."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dsa_indexer

    tile, piece_rows, rows, cached = 300, 128, 1024, 40_000
    indexer = _indexer("fp4")
    gen = torch.Generator().manual_seed(4)
    q, q_scale, k, k_scale, weights, ks, ke, num_keys = _chunk_inputs("fp4", rows, cached, gen)
    monkeypatch.setattr(dsa_indexer, "_INDEXER_MQA_LOGITS_ELEM_BUDGET", tile * num_keys)
    assert indexer.prefill_q_tile(rows, num_keys) == tile
    owner = _owner_rows(indexer, q, q_scale, k, k_scale, weights, ks, ke, tile)
    assert (owner >= 0).all()

    shared = torch.full((rows, 2048), -7, dtype=torch.int32, device="cuda")
    for lo, hi, tier in share.chunk_pieces(rows, num_keys, piece_rows):
        out = torch.full((hi - lo, 2048), -7, dtype=torch.int32, device="cuda")
        share.score_piece(
            indexer, q, k, k_scale, weights, ks, ke, out, lo, hi, tier, q_scale=q_scale
        )
        shared[lo:hi] = out
    assert torch.equal(shared, owner)
    # Without the scale words the FP4 logits refuse the piece.
    out = torch.empty((piece_rows, 2048), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="packed per-32 scale"):
        share.score_piece(indexer, q, k, k_scale, weights, ks, ke, out, 0, piece_rows, tile)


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


@pytest.mark.cpu_only
def test_recv_budget_counts_fp4_bytes(monkeypatch):
    """The gathered-bytes cap prices a taken chunk by its key format: FP4 keys and queries take about half the FP8
    bytes, so a cap that fits one FP8 chunk fits two FP4 ones."""
    rows, keys = 2048, 300_000
    fp8 = keys * share._SHARE_KEY_BYTES[False] + rows * share._SHARE_ROW_BYTES[False]
    fp4 = keys * share._SHARE_KEY_BYTES[True] + rows * share._SHARE_ROW_BYTES[True]
    monkeypatch.setenv("TRTLLM_K31_DSA_SHARE_MAX_RECV_BYTES", str(2 * fp4))
    assert fp8 < 2 * fp4 < 2 * fp8
    # Rank 0 is the straggler with two long chunks; ranks 1-3 have little work.
    columns = [
        [1, 1, 1, 1],
        [100, 1, 1, 1],
        [rows, 0, 0, 0],
        [keys, 0, 0, 0],
        [rows, 0, 0, 0],
        [keys, 0, 0, 0],
    ]
    plan8 = share.build_plan(columns, 1, [], use_fp4=False)
    plan4 = share.build_plan(columns, 1, [], use_fp4=True)
    assert [(e.owner, e.slot) for e in plan8.entries] == [(0, 0)]
    assert [(e.owner, e.slot) for e in plan4.entries] == [(0, 0), (0, 1)]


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
def test_skip_ranks_take_pieces(monkeypatch):
    """With TRTLLM_K31_DSA_SHARE_SKIP_TAKERS=1 the skip ranks join as takers with no work and no offers: every rank
    derives one plan, the owner keeps its chunk index, the pieces tile the chunk in its owner tiles and the skip
    ranks score some of them; the other ranks' descriptors are unchanged."""
    monkeypatch.delenv(share._SKIP_TAKERS_ENV, raising=False)
    columns_off, _ = _exchange(_dummy_step())
    monkeypatch.setenv(share._SKIP_TAKERS_ENV, "1")
    columns, chunks = _exchange(_dummy_step())
    assert [columns[i][28] for i in range(len(columns))] == [share._TAKER] + [0] * (
        share.num_descriptor_counts() - 1
    )
    assert [c[:28] for c in columns] == [c[:28] for c in columns_off]
    plans = [share.build_plan(columns, r, chunks[r]) for r in range(32)]
    assert all(p is not None for p in plans)
    assert len({str(_canon(p)) for p in plans}) == 1
    assert plans[5].local_chunks == [0] and all(
        not p.local_chunks for i, p in enumerate(plans) if i != 5
    )
    pieces = sorted(plans[0].pieces, key=lambda p: p.lo)
    assert [(p.lo, p.hi, p.tier) for p in pieces] == share.chunk_pieces(
        12288, 812_000, share._SHARE_PIECE_ROWS
    )
    assert {p.rank for p in pieces} & {28, 29, 30, 31}


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "veto",
    [
        pytest.param(dict(cuda_graph=True), id="cuda-graph"),
        pytest.param(dict(num_contexts=0, num_ctx_tokens=0), id="no-context"),
    ],
)
def test_skip_takers_keep_the_other_vetoes(monkeypatch, veto):
    """A rank that runs no context indexer call still vetoes the share with the skip takers on."""
    monkeypatch.setenv(share._SKIP_TAKERS_ENV, "1")
    steps = _dummy_step(dummies=(28,))
    steps[31] = _step_metadata([(4096, 300_000)], **veto)
    columns, chunks = _exchange(steps)
    assert columns[0][31] == 0
    assert all(share.build_plan(columns, r, chunks[r]) is None for r in range(32))


@pytest.mark.cpu_only
def test_skip_takers_change_nothing_without_skip_ranks(monkeypatch):
    """With no rank skipping its indexer the flag changes no descriptor and no plan (random DEP4-DEP32 steps)."""
    import random

    rng = random.Random(7)
    for _ in range(500):
        world = rng.choice([4, 8, 16, 32])
        steps = [
            _step_metadata(
                [
                    (
                        rng.choice([512, 1024, 4096, 12288]),
                        rng.choice([3000, 150_000, 210_000, 900_000]),
                    )
                    for _ in range(rng.randint(1, 3))
                ]
            )
            for _ in range(world)
        ]
        results = []
        for flag in (None, "1"):
            if flag is None:
                monkeypatch.delenv(share._SKIP_TAKERS_ENV, raising=False)
            else:
                monkeypatch.setenv(share._SKIP_TAKERS_ENV, flag)
            columns, chunks = _exchange(steps)
            results.append(
                (
                    columns,
                    chunks,
                    [_canon(share.build_plan(columns, r, chunks[r])) for r in range(world)],
                )
            )
        assert results[0] == results[1]
