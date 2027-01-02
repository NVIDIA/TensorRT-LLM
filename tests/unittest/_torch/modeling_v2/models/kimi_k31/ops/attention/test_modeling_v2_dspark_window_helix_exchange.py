# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GQA DSpark drafter's Helix block decode through the engine's exchange and combine
(``ops/attention/dspark_window.helix_gqa_window_shard_attention``).

GPU (one GPU): every CP rank's pool, plan and partial are simulated in one process. The engine's all-to-all is
replaced by the exchange it performs (rank ``r`` receives head shard ``r`` of every rank's partial and LSE), for
the NCCL transport and for the MNNVL FIFO, so the engine's reformat and its combine kernel run as in a multi-rank
forward. Each rank's result is compared with the path it replaces (the all-gathered partials merged by
``combine_helix_partials``, then the rank's heads) and with dense per-query attention. The real exchange runs in
the helix8 end-to-end runs.

CPU: the drafter takes an exchange mapping only of the CP group that shards its context rows.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dspark_window import (
    gqa_window_attention_reference,
    helix_gqa_window_partial,
    helix_gqa_window_plan,
    helix_gqa_window_shard_attention,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.helix_draft_shard import (
    combine_helix_partials,
)

__extra_import_path__ = ["../.."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above

gpu = on_sm(103, 107, reason="the Helix combine kernels run on a GPU")

_CELLS = {
    # Contexts shorter than the window (the window floors at position 0), inside it and well past it.
    "cp2": dict(
        cp=2, kv_heads=4, group=3, head_dim=8, page=4, window=16, block=5, ctx=(0, 2, 15, 40)
    ),
    "cp4": dict(
        cp=4, kv_heads=4, group=3, head_dim=8, page=4, window=16, block=5, ctx=(0, 2, 15, 40)
    ),
    # The drafter's heads on the helix8 target: 96 query heads over 16 KV heads, 64 wide, 12 heads per rank.
    "cp8-drafter-heads": dict(
        cp=8, kv_heads=16, group=6, head_dim=64, page=8, window=48, block=4, ctx=(0, 5, 70, 300)
    ),
}


def _decode(cell: dict, seed: int, device: str):
    """One block decode's dense inputs and every CP rank's pool and plan.

    Global page ``g`` of a request lives on CP rank ``g % cp`` as local page ``g // cp``; a rank's pool is NaN
    wherever it holds no committed row, so a padding slot that reached the result would show. Keys, values and
    queries are BF16, so the dense reference reads what the pools hold.

    Returns:
        ``(ctx_len, keys, values, query)`` on the CPU, then ``(flat_query, block_rows, ranks)`` on ``device``:
        ``[B * block, H, head_dim]`` queries, ``[B * block, row]`` block rows and ``(pool, plan)`` per CP rank.
    """
    g = torch.Generator().manual_seed(seed)
    cp, kv_heads, head_dim = cell["cp"], cell["kv_heads"], cell["head_dim"]
    page, block = cell["page"], cell["block"]
    ctx_len = torch.tensor(cell["ctx"])
    batch = len(cell["ctx"])
    positions = int(ctx_len.max()) + block
    shape = (batch, positions, kv_heads, head_dim)
    keys = torch.randn(shape, generator=g).bfloat16()
    values = torch.randn(shape, generator=g).bfloat16()
    query = torch.randn((batch, block, kv_heads * cell["group"], head_dim), generator=g).bfloat16()
    rows = torch.cat((keys.flatten(2), values.flatten(2)), dim=-1)
    block_rows = torch.stack(
        [rows[b, int(ctx_len[b]) + j] for b in range(batch) for j in range(block)]
    )
    global_pages = -(-positions // page)
    local_pages = -(-global_pages // cp)
    table = torch.arange(batch * local_pages).view(batch, local_pages)
    ranks = []
    for cp_rank in range(cp):
        pool = torch.full(
            (batch * local_pages, page, rows.shape[-1]), torch.nan, dtype=torch.bfloat16
        )
        for b in range(batch):
            for p in range(cp_rank, global_pages, cp):
                held = rows[b, p * page : min((p + 1) * page, int(ctx_len[b]))]
                pool[table[b, p // cp], : held.shape[0]] = held
        plan = helix_gqa_window_plan(
            table.to(device), ctx_len.to(device), block, cell["window"], page, cp, cp_rank
        )
        ranks.append((pool.to(device), plan))
    flat_query = query.reshape(batch * block, -1, head_dim).to(device)
    return (ctx_len, keys, values, query), (flat_query, block_rows.to(device), ranks)


def _mapping(cp: int, rank: int, nccl: bool):
    return SimpleNamespace(
        cp_size=cp,
        cp_rank=rank,
        cp_group=list(range(cp)),
        cp_config={"use_nccl_for_alltoall": nccl},
    )


def _nccl_exchange(sent, cp: int, rank: int):
    """The engine's ``alltoall_helix`` as CP rank ``rank`` sees it: it sends its own chunks and receives chunk
    ``rank`` of every rank's partial and of every rank's LSE."""

    def alltoall(chunks, group):
        assert group == list(range(cp))
        assert len(chunks) == 2 * cp
        assert all(torch.equal(got, want) for got, want in zip(chunks, sent[rank]))
        return [
            torch.stack([sent[s][rank] for s in range(cp)]),
            torch.stack([sent[s][cp + rank] for s in range(cp)]),
        ]

    return alltoall


class _FifoExchange:
    """The engine's ``HelixAllToAllNative`` as CP rank ``rank`` sees it: ``alltoall_native`` takes the rank's own
    fields ``[rows, cp, width]`` and returns head shard ``rank`` of every rank's fields, by sender."""

    def __init__(self, partials, lses, cp: int, rank: int):
        self._fields = (partials, lses)
        self._cp = cp
        self._rank = rank

    def get(self, mapping):
        assert mapping.cp_rank == self._rank
        return self

    def alltoall_native(self, partial_o, softmax_stats, zero_kv_mask=None, is_lse=False):
        assert is_lse and zero_kv_mask is None
        received = []
        for own, per_rank in zip((partial_o, softmax_stats), self._fields):
            rows = own.shape[0]
            assert own.is_contiguous() and own.shape[:2] == (rows, self._cp)
            assert torch.equal(own, per_rank[self._rank].reshape(own.shape))
            received.append(
                torch.stack([t.reshape(rows, self._cp, -1)[:, self._rank] for t in per_rank], dim=1)
            )
        return received


@gpu
@pytest.mark.parametrize("transport", ["nccl", "fifo"])
@pytest.mark.parametrize("name", list(_CELLS))
def test_rank_shards_match_the_all_gather_merge_and_dense_attention(name, transport, monkeypatch):
    from tensorrt_llm._torch.attention import attention as engine

    cell = _CELLS[name]
    cp, kv_heads, head_dim = cell["cp"], cell["kv_heads"], cell["head_dim"]
    (ctx_len, keys, values, query), (flat_query, block_rows, ranks) = _decode(cell, 7, "cuda")
    partials, lses = zip(
        *(
            helix_gqa_window_partial(flat_query, pool, plan, block_rows, kv_heads, head_dim)
            for pool, plan in ranks
        )
    )
    rows, num_heads = lses[0].shape
    heads = num_heads // cp
    # Some rank holds no row of some query, which the exchange carries as a zero partial and an LSE of -inf.
    assert any(bool(torch.isneginf(lse).any()) for lse in lses)
    # The path the exchange replaces: every rank's partial all-gathered and merged, the rank's heads kept after.
    replaced = combine_helix_partials(torch.stack(partials), torch.stack(lses))
    dense = gqa_window_attention_reference(query, keys, values, ctx_len, cell["window"])
    dense = dense.reshape(rows, num_heads, head_dim).to("cuda")
    # What every rank sends over the NCCL transport: the reformat of its own partial and LSE.
    sent = [
        engine._helix_nccl_pre_alltoall(
            partials[s].reshape(rows, -1), lses[s].view(rows, num_heads, 1), None, cp, True
        )
        for s in range(cp)
    ]
    for rank, (pool, plan) in enumerate(ranks):
        if transport == "nccl":
            monkeypatch.setattr(engine, "alltoall_helix", _nccl_exchange(sent, cp, rank))
        else:
            monkeypatch.setattr(
                engine, "HelixAllToAllNative", _FifoExchange(partials, lses, cp, rank)
            )
        got = helix_gqa_window_shard_attention(
            flat_query,
            pool,
            plan,
            block_rows,
            kv_heads,
            head_dim,
            _mapping(cp, rank, transport == "nccl"),
        )
        shard = slice(rank * heads, (rank + 1) * heads)
        assert got.dtype == torch.bfloat16 and got.shape == (rows, heads, head_dim)
        assert torch.isfinite(got).all()
        # Both merge the same BF16 partials in FP32, in a different order of operations: at most one BF16
        # rounding step apart.
        torch.testing.assert_close(got.float(), replaced[:, shard].float(), rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(got.float(), dense[:, shard].float(), rtol=2e-2, atol=2e-2)


@pytest.mark.cpu_only
def test_the_drafter_takes_an_exchange_mapping_of_its_own_cp_group_only():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_drafter import (
        _helix_exchange_mapping,
    )
    from tensorrt_llm.mapping import Mapping

    def helix(rank: int, cp: int = 4, **cp_config) -> Mapping:
        return Mapping(
            world_size=cp,
            rank=rank,
            tp_size=1,
            cp_size=cp,
            cp_config={"cp_type": "HELIX", **cp_config},
        )

    shard = helix(1)
    target = helix(1, use_nccl_for_alltoall=False)
    # Without an exchange mapping the drafter all-gathers its partials, sharded context or not.
    assert _helix_exchange_mapping(None, None) is None
    assert _helix_exchange_mapping(shard, None) is None
    assert _helix_exchange_mapping(shard, target) is target
    with pytest.raises(ValueError, match="page-sharded"):
        _helix_exchange_mapping(None, target)
    for other in (helix(2), helix(1, cp=2), Mapping(world_size=4, rank=1, tp_size=4)):
        with pytest.raises(ValueError, match="CP group"):
            _helix_exchange_mapping(shard, other)
