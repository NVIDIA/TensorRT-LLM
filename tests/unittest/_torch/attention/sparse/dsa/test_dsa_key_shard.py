# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exactness of the key-sharded DSA decode Top-K merge (dsa/key_shard.py) with emulated ranks on one GPU.

Every rank's buffer is a local tensor, so the pack of all ranks runs before the merges. Each
rank's local selection is the exact (score desc, index asc) top-``local_k`` of its owned keys.
The merged rows must equal the unsharded selection ``(fkey(score) desc, token index asc)`` as
index sets, on every rank, over two calls (both buffer slots), and all ranks must write the same
rows; with sorted pushes every row is rank-major and ascending within each rank. ``local_k`` 32
forces the exact fallback (re-selection from every rank's local scores) on every long row.

The Helix form (``merge_owned``) must give every rank its own share of that selection as local token
indices; its gate, its local Top-L and the score comparison of its debug cross-check are tested too.
"""

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version

skip_no_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() < 90,
    reason="needs an SM90+ GPU (Triton atomics, sys scope)",
)
skip_no_cute_topk = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() < 100 or not IS_CUTLASS_DSL_AVAILABLE,
    reason="needs a Blackwell GPU and the CuTe DSL (radix-filter Top-K)",
)

K = 2048
TPB = 64


def _fkey(scores: torch.Tensor) -> torch.Tensor:
    bits = scores.view(torch.int32).long()
    return torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)


def _top(scores: torch.Tensor, positions: torch.Tensor, k: int, gen=None) -> torch.Tensor:
    """Exact (fkey desc, position asc) top-k of ``scores`` at ``positions``; returns positions. With ``gen``, ties
    are broken in a random order instead (a valid Top-K by score, not the deterministic one)."""
    if positions.numel() <= k:
        return positions
    key = _fkey(scores)
    if gen is None:
        order = torch.argsort(positions, stable=True)
    else:
        order = torch.randperm(positions.numel(), device=positions.device, generator=gen)
    order = order[torch.argsort(-key[order], stable=True)]
    return positions[order[:k]]


def _local_positions(n: int, rank: int, world: int) -> torch.Tensor:
    blocks = torch.arange(rank, max(rank, -(-n // TPB)), world, device="cuda")
    pos = (blocks[:, None] * TPB + torch.arange(TPB, device="cuda")[None, :]).reshape(-1)
    return pos[pos < n]


def _make_rows(kind: str, lens, gen):
    rows = []
    for n in lens:
        if kind == "normal":
            s = torch.randn(n, device="cuda", generator=gen)
        elif kind == "ties":
            # few distinct values: exact ties at the Top-K boundary
            s = torch.randint(0, 6, (n,), device="cuda", generator=gen).float() * 0.25
        elif kind == "zeros":
            s = torch.zeros(n, device="cuda")
            s[1::2] = -0.0
            s[: n // 3] = torch.randn(n // 3, device="cuda", generator=gen)
        elif kind == "inf":
            s = torch.full((n,), float("inf"), device="cuda")
            s[::3] = -float("inf")
            s[1::5] = 1.0
        else:  # local hot spot: the best keys are recent and contiguous
            s = torch.randn(n, device="cuda", generator=gen) * 0.1
            s[max(0, n - 3000) :] += 5.0
        rows.append(s)
    return rows


def _rank_major_ascending(out: torch.Tensor, world: int) -> bool:
    """Every row's valid entries run rank by rank (the owner of position p is (p // TPB) % world), ascending."""
    for row in out:
        v = row[row >= 0].long()
        if v.numel() < 2:
            continue
        owner = (v // TPB) % world
        same = owner[1:] == owner[:-1]
        if not (bool((owner[1:] >= owner[:-1]).all()) and bool(((v[1:] > v[:-1]) | ~same).all())):
            return False
    return True


def _run(ks, world, rows, local_k, calls=2, tie_gen=None, sorted_rows=True, pdl=False):
    R = len(rows)
    width = max(-(-max(s.numel() for s in rows) // (TPB * world)) * TPB, 4)
    need = ks.KeyShardTopKMerge.bytes_needed(R, K, world, local_k, width)
    bufs = [torch.zeros(need, dtype=torch.uint8, device="cuda") for _ in range(world)]
    merges = [
        ks.KeyShardTopKMerge(bufs, r, R, K, width, local_k=local_k, max_spin=1 << 20)
        for r in range(world)
    ]
    for m in merges:
        m.sorted_rows = sorted_rows
        m.pdl = pdl
    ref = [set(_top(s, torch.arange(s.numel(), device="cuda"), K).tolist()) for s in rows]
    for _ in range(calls):
        for r in range(world):
            # The local logits kernel writes into the merge workspace.
            logits = merges[r].local_logits[:R]
            logits.fill_(-1.0)
            local = torch.full((R, local_k), -1, dtype=torch.int32, device="cuda")
            lens = torch.zeros(R, dtype=torch.int32, device="cuda")
            for i, s in enumerate(rows):
                pos = _local_positions(s.numel(), r, world)
                logits[i, : pos.numel()] = s[pos]
                lens[i] = pos.numel()
                sel = _top(s[pos], torch.arange(pos.numel(), device="cuda"), local_k, tie_gen)
                local[i, : sel.numel()] = sel.int()
            merges[r].pack(local, lens)
        outs = []
        for r in range(world):
            out = torch.full((R, K), -7, dtype=torch.int32, device="cuda")
            merges[r].merge(out)
            outs.append(out)
        for out in outs:
            got = [set(x[x >= 0].tolist()) for x in out]
            assert got == ref
            nvalid = (out >= 0).sum(1)
            prefix = torch.arange(K, device="cuda")[None, :] < nvalid[:, None]
            assert torch.equal(out >= 0, prefix) and bool((out[~prefix] == -1).all())
            if sorted_rows:
                assert _rank_major_ascending(out, world)
        assert all(torch.equal(outs[0], o) for o in outs[1:]), "ranks disagree"
    return [m.stats() for m in merges]


@skip_no_sm90
@pytest.mark.parametrize("world", [2, 16])
@pytest.mark.parametrize("kind", ["normal", "ties", "zeros", "inf", "hotspot"])
@pytest.mark.parametrize("local_k", [512, 256, 32])
@pytest.mark.parametrize("local_ties", ["det", "random"])
def test_key_shard_merge_exact(world, kind, local_k, local_ties):
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    gen = torch.Generator(device="cuda")
    gen.manual_seed(world * 100 + len(kind))
    lens = [1, 63, 1500, 2048, 2049, 3000, 20000, 70000]
    tie_gen = gen if local_ties == "random" else None
    stats = _run(ks, world, _make_rows(kind, lens, gen), local_k, tie_gen=tie_gen)
    assert all(s[3] == 0 for s in stats), "spin timeout"
    assert all(s[1] == 0 for s in stats), "epoch ticket not reset"
    if local_k * world < K:
        # rows with more keys than the ranks send cannot pass the certificate
        assert stats[0][2] > 0


@skip_no_sm90
@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("local_k", [512, 32])
def test_key_shard_merge_exact_pdl(world, local_k):
    """Programmatic dependent launch of the pack and merge gives the same rows as plain launches."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    gen = torch.Generator(device="cuda")
    gen.manual_seed(world + local_k)
    lens = [1, 63, 2049, 3000, 20000, 70000]
    stats = _run(ks, world, _make_rows("hotspot", lens, gen), local_k, pdl=True)
    assert all(s[3] == 0 for s in stats), "spin timeout"
    assert all(s[1] == 0 for s in stats), "epoch ticket not reset"


def _run_owned(
    ks, world, rows, local_k, owner_rows, calls=2, checked=False, push_first=0, shuffle=None
):
    """Helix form of the merge: every rank keeps only its own winners, as local token indices, and their count.

    Rank ``r``'s rows must be the unsharded Top-K restricted to the keys ``r`` owns (page ``g`` on rank
    ``g % world`` as local page ``g // world``), kept entries first and ascending, the rest ``-1``; the kept counts
    must match and add up to the row's Top-K size over the ranks. Runs both receive slots (two calls).

    ``checked``: the checksum publish. Where the workspace fuses the rows, every rank's pack + merge kernel runs
    at once, each on its own stream (the kernels wait for each other, as on the ranks of a real group).
    ``push_first``: the row limit of the push-first kernel, one value or one per rank (0: the sorting kernel).
    ``shuffle``: a generator; every rank hands its candidates over in a random order, the ``-1`` padding of a
    short row included (a merge that writes sorted rows takes them in any order).
    """
    R = len(rows)
    width = max(-(-max(s.numel() for s in rows) // (TPB * world)) * TPB, 4)
    need = ks.KeyShardTopKMerge.bytes_needed(R, K, world, local_k, width)
    bufs = [torch.zeros(need, dtype=torch.uint8, device="cuda") for _ in range(world)]
    limits = push_first if isinstance(push_first, (list, tuple)) else [push_first] * world
    merges = [
        ks.KeyShardTopKMerge(
            bufs,
            r,
            R,
            K,
            width,
            local_k=local_k,
            # A checked one-kernel merge waits for the other ranks' launches: seconds at most, so that a merge
            # that never completes fails the test (a counted timeout) instead of holding it.
            max_spin=1 << 26 if checked else 1 << 20,
            owner_rows=owner_rows,
            pdl=False,
            checked=checked,
            push_first_rows=limits[r],
        )
        for r in range(world)
    ]
    fused = checked and merges[0].fuses(R)
    for r in range(world):
        assert merges[r].pushes_first(R) == bool(fused and R <= limits[r])
    streams = [torch.cuda.Stream() for _ in range(world)] if fused else []
    ref = [_top(s, torch.arange(s.numel(), device="cuda"), K) for s in rows]
    want = []
    for r in range(world):
        per_row = []
        for sel in ref:
            block = sel // TPB
            mine = sel[block % world == r]
            per_row.append(sorted(((mine // TPB) // world * TPB + mine % TPB).tolist()))
        want.append(per_row)
    for _ in range(calls):
        packed = []
        for r in range(world):
            logits = merges[r].local_logits[:R]
            logits.fill_(-1.0)
            local = torch.full((R, local_k), -1, dtype=torch.int32, device="cuda")
            lens = torch.zeros(R, dtype=torch.int32, device="cuda")
            for i, s in enumerate(rows):
                pos = _local_positions(s.numel(), r, world)
                logits[i, : pos.numel()] = s[pos]
                lens[i] = pos.numel()
                sel = _top(s[pos], torch.arange(pos.numel(), device="cuda"), local_k)
                local[i, : sel.numel()] = sel.int()
                if shuffle is not None:
                    local[i] = local[i][torch.randperm(local_k, device="cuda", generator=shuffle)]
            packed.append((local, lens))
            if not fused:
                merges[r].pack(local, lens)
        outs = [torch.full((R, K), -7, dtype=torch.int32, device="cuda") for _ in range(world)]
        counts = [torch.full((R,), -7, dtype=torch.int32, device="cuda") for _ in range(world)]
        # The "keeps nothing" flags as bytes, preset to a value the merge never writes and one row longer than
        # the merge: it must write every row (0 or 1) and leave the extra one alone.
        flag_bytes = [
            torch.full((R + 1,), 2, dtype=torch.uint8, device="cuda") for _ in range(world)
        ]
        if owner_rows:
            # Every owner publishes its rows' thresholds before any rank selects (the ranks run concurrently in a
            # real group; here one GPU runs them in turn). The owner-row merge writes no flags.
            for r in range(world):
                merges[r].merge_owned_begin(R)
            for r in range(world):
                merges[r].merge_owned_end(outs[r], counts[r])
        elif fused:
            torch.cuda.synchronize()
            for r in range(world):
                with torch.cuda.stream(streams[r]):
                    merges[r].pack_merge_owned(
                        *packed[r], outs[r], counts[r], flag_bytes[r].view(torch.bool)
                    )
            for stream in streams:
                stream.synchronize()
        else:
            for r in range(world):
                merges[r].merge_owned(outs[r], counts[r], flag_bytes[r].view(torch.bool))
        total = torch.zeros(R, dtype=torch.int64, device="cuda")
        for r in range(world):
            out, count = outs[r], counts[r]
            nvalid = (out >= 0).sum(1)
            assert torch.equal(nvalid.int(), count), (
                f"rank {r}: counts differ from the kept entries"
            )
            if not owner_rows:
                assert torch.equal(flag_bytes[r][:R], (count == 0).to(torch.uint8)), (
                    f"rank {r}: empty-row flags"
                )
                assert int(flag_bytes[r][R]) == 2, f"rank {r}: wrote past the rows"
            prefix = torch.arange(K, device="cuda")[None, :] < nvalid[:, None]
            assert torch.equal(out >= 0, prefix) and bool((out[~prefix] == -1).all())
            for i in range(R):
                assert out[i, : int(nvalid[i])].tolist() == want[r][i], f"rank {r} row {i}"
            total += nvalid
        assert total.tolist() == [min(K, s.numel()) for s in rows]
    return [m.stats() for m in merges]


@skip_no_sm90
@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("kind", ["normal", "ties", "hotspot"])
@pytest.mark.parametrize("local_k", [512, 32])
@pytest.mark.parametrize("owner_rows", [False, True])
def test_key_shard_merge_owned_exact(world, kind, local_k, owner_rows):
    """The Helix merge (``merge_owned``): each rank's own share of the exact global Top-K and its count."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    gen = torch.Generator(device="cuda")
    gen.manual_seed(world * 1000 + len(kind) + local_k)
    # Includes a row with no key at all and rows shorter than one page per rank.
    lens = [0, 1, 63, 130, 1500, 2048, 2049, 3000, 20000, 70000]
    rows = _make_rows(kind, lens, gen)
    stats = _run_owned(ks, world, rows, local_k, owner_rows)
    assert all(s[3] == 0 for s in stats), "spin timeout"
    assert all(s[1] == 0 for s in stats), "epoch ticket not reset"
    if local_k * world < K:
        assert stats[0][2] > 0


@skip_no_sm90
@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("kind", ["normal", "ties", "hotspot"])
@pytest.mark.parametrize("local_k", [512, 128])
def test_key_shard_merge_owned_checked(world, kind, local_k):
    """The Helix merge with the checksum publish, pack and merge as one kernel per rank: the rows of
    ``merge_owned`` (a checked merge needs world * local_k >= 256 keys per row)."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    gen = torch.Generator(device="cuda")
    gen.manual_seed(world * 1000 + len(kind) + local_k)
    lens = [0, 1, 63, 130, 1500, 2048, 2049, 3000, 20000, 70000]
    assert len(lens) <= ks.KEY_SHARD_FUSED_MAX_ROWS
    stats = _run_owned(ks, world, _make_rows(kind, lens, gen), local_k, False, checked=True)
    assert all(s[3] == 0 for s in stats), "spin timeout"
    assert all(s[1] == 0 for s in stats), "epoch ticket not reset"
    if local_k * world < K:
        assert stats[0][2] > 0


@skip_no_sm90
def test_key_shard_merge_owned_checked_many_rows():
    """More rows than one kernel serves: the checked pack and merge as two kernels."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    gen = torch.Generator(device="cuda")
    gen.manual_seed(11)
    rows = ks.KEY_SHARD_FUSED_MAX_ROWS + 9
    lens = ([0, 1, 63, 130, 700, 2049, 5000] * rows)[:rows]
    stats = _run_owned(ks, 8, _make_rows("normal", lens, gen), 512, False, calls=2, checked=True)
    assert all(s[3] == 0 for s in stats), "spin timeout"
    assert all(s[1] == 0 for s in stats), "epoch ticket not reset"


@skip_no_sm90
@pytest.mark.parametrize("bit", [0, 33, 60])
def test_key_shard_checked_merge_waits_for_a_complete_row(bit):
    """A row whose keys do not add up to the published checksum (a store still on its way) is not taken: the merge
    spins until they do, and then writes the rows of a complete publish. ``bit``: the bit of one key that differs
    (a token index bit, a low and a high bit of the score)."""
    import time

    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    world, local_k, R = 2, 512, 1
    gen = torch.Generator(device="cuda")
    gen.manual_seed(5)
    scores = torch.randn(6000, device="cuda", generator=gen)
    width = -(-scores.numel() // (TPB * world)) * TPB
    need = ks.KeyShardTopKMerge.bytes_needed(R, K, world, local_k, width)
    bufs = [torch.zeros(need, dtype=torch.uint8, device="cuda") for _ in range(world)]
    merges = [
        # Minutes of polls at most: the merge must outlast the wait below, and a merge that never completes
        # must still end the test.
        ks.KeyShardTopKMerge(
            bufs, r, R, K, width, local_k=local_k, max_spin=1 << 31, pdl=False, checked=True
        )
        for r in range(world)
    ]
    for r in range(world):
        pos = _local_positions(scores.numel(), r, world)
        merges[r].local_logits[0].fill_(-1.0)
        merges[r].local_logits[0, : pos.numel()] = scores[pos]
        lens = torch.tensor([pos.numel()], dtype=torch.int32, device="cuda")
        local = torch.full((R, local_k), -1, dtype=torch.int32, device="cuda")
        sel = _top(scores[pos], torch.arange(pos.numel(), device="cuda"), local_k)
        local[0, : sel.numel()] = sel.int()
        merges[r].pack(local, lens)
    torch.cuda.synchronize()
    # First epoch: slot 1. Rank 1's receive cell of rank 0's keys starts at keys[slot * rows * W * L].
    cell = merges[1].keys[R * world * local_k :]
    kept = cell[3].clone()
    cell[3] = kept ^ (1 << bit)
    torch.cuda.synchronize()
    out = torch.full((R, K), -7, dtype=torch.int32, device="cuda")
    count = torch.full((R,), -7, dtype=torch.int32, device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        merges[1].merge_owned(out, count)
    time.sleep(0.2)
    assert not stream.query(), "the merge took a row that does not add up"
    cell[3] = kept
    stream.synchronize()
    ref = _top(scores, torch.arange(scores.numel(), device="cuda"), K)
    mine = ref[(ref // TPB) % world == 1]
    want = sorted(((mine // TPB) // world * TPB + mine % TPB).tolist())
    assert int(count[0]) == len(want) and out[0, : len(want)].tolist() == want
    assert merges[1].stats()[3] == 0


@skip_no_sm90
@pytest.mark.parametrize("merges_before", [0, 65535])
def test_key_shard_checked_merge_gives_up_with_empty_rows(merges_before):
    """A checked merge whose peers never publish stops after ``max_spin`` polls: every row keeps nothing, and the
    timeouts are counted. After 65535 merges the epoch's 16 bits in a word are zero, like the word of a cell that
    was never written: its zero keys must still not add up."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    world, local_k, R, width = 2, 512, 3, 4096
    need = ks.KeyShardTopKMerge.bytes_needed(R, K, world, local_k, width)
    bufs = [torch.zeros(need, dtype=torch.uint8, device="cuda") for _ in range(world)]
    merge = ks.KeyShardTopKMerge(
        bufs, 0, R, K, width, local_k=local_k, max_spin=2000, pdl=False, checked=True
    )
    merge.state[0] = merges_before
    # This rank publishes its own keys; rank 1 never does.
    scores = torch.randn(R, width, device="cuda")
    merge.local_logits[:R] = scores
    lens = torch.full((R,), width, dtype=torch.int32, device="cuda")
    local = torch.topk(scores, local_k, dim=1).indices.int().contiguous()
    out = torch.full((R, K), -7, dtype=torch.int32, device="cuda")
    count = torch.full((R,), -7, dtype=torch.int32, device="cuda")
    empty = torch.zeros(R, dtype=torch.bool, device="cuda")
    merge.pack_merge_owned(local, lens, out, count, empty)
    torch.cuda.synchronize()
    assert bool((out == -1).all()) and bool((count == 0).all()) and bool(empty.all())
    assert merge.stats()[3] == R


@skip_no_sm90
def test_key_shard_checked_merge_rejects_a_row_of_65536_merges_ago():
    """A row the ranks published 65536 merges earlier sits in the same receive slot with the same 16 epoch bits in
    its words, and it is complete. A merge that finds it before the ranks' new keys arrive must not take it."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    world, local_k, R = 2, 512, 1
    gen = torch.Generator(device="cuda")
    gen.manual_seed(7)
    scores = torch.randn(6000, device="cuda", generator=gen)
    width = -(-scores.numel() // (TPB * world)) * TPB
    need = ks.KeyShardTopKMerge.bytes_needed(R, K, world, local_k, width)
    bufs = [torch.zeros(need, dtype=torch.uint8, device="cuda") for _ in range(world)]
    merges = [
        ks.KeyShardTopKMerge(
            bufs, r, R, K, width, local_k=local_k, max_spin=2000, pdl=False, checked=True
        )
        for r in range(world)
    ]
    outs = [torch.full((R, K), -7, dtype=torch.int32, device="cuda") for _ in range(world)]
    counts = [torch.full((R,), -7, dtype=torch.int32, device="cuda") for _ in range(world)]
    for r in range(world):
        pos = _local_positions(scores.numel(), r, world)
        merges[r].local_logits[0].fill_(-1.0)
        merges[r].local_logits[0, : pos.numel()] = scores[pos]
        lens = torch.tensor([pos.numel()], dtype=torch.int32, device="cuda")
        local = torch.full((R, local_k), -1, dtype=torch.int32, device="cuda")
        sel = _top(scores[pos], torch.arange(pos.numel(), device="cuda"), local_k)
        local[0, : sel.numel()] = sel.int()
        merges[r].pack(local, lens)
    for r in range(world):
        merges[r].merge_owned(outs[r], counts[r])
    torch.cuda.synchronize()
    assert int(counts[0][0]) + int(counts[1][0]) == K and merges[1].stats()[3] == 0
    # 65536 merges later (none of them used this row), before any rank has published again.
    merges[1].state[0] += 65535
    merges[1].merge_owned(outs[1], counts[1])
    torch.cuda.synchronize()
    assert int(counts[1][0]) == 0 and bool((outs[1] == -1).all())
    assert merges[1].stats()[3] == 1


@skip_no_sm90
def test_key_shard_checked_merge_needs_a_key_per_thread():
    """Fewer keys per row than the threads of a merge program: no checked workspace (the keys would be a tensor
    every warp holds a copy of, and the program's warps could disagree on a row that is still arriving)."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    world, local_k, R, width = 2, 32, 1, 256
    need = ks.KeyShardTopKMerge.bytes_needed(R, K, world, local_k, width)
    bufs = [torch.zeros(need, dtype=torch.uint8, device="cuda") for _ in range(world)]
    with pytest.raises(AssertionError, match="per thread"):
        ks.KeyShardTopKMerge(bufs, 0, R, K, width, local_k=local_k, pdl=False, checked=True)
    with pytest.raises(AssertionError, match="without PDL"):
        ks.KeyShardTopKMerge(bufs, 0, R, K, width, local_k=512, pdl=True, checked=True)


@skip_no_sm90
@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("kind", ["normal", "ties", "hotspot"])
@pytest.mark.parametrize("local_k", [512, 128])
def test_key_shard_merge_owned_push_first(world, kind, local_k):
    """The one-kernel Helix merge that pushes its keys before it sorts them: the rows of ``merge_owned``, on the
    candidate path and on the exact re-selection (2 ranks, or 128 keys per rank), from local Top-K rows in a
    random order, with the padding of the short rows anywhere in them."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    gen = torch.Generator(device="cuda")
    gen.manual_seed(world * 1000 + len(kind) + local_k)
    lens = [0, 1, 63, 130, 1500, 2048, 2049, 3000, 20000, 70000]
    rows = _make_rows(kind, lens, gen)
    stats = _run_owned(
        ks, world, rows, local_k, False, checked=True, push_first=len(lens), shuffle=gen
    )
    assert all(s[3] == 0 for s in stats), "spin timeout"
    assert all(s[1] == 0 for s in stats), "epoch ticket not reset"
    if local_k * world < K:
        assert stats[0][2] > 0


@skip_no_sm90
@pytest.mark.parametrize("limits", [[4] * 8, [64, 0] * 4])
def test_key_shard_push_first_row_limit_and_mixed_ranks(limits):
    """More rows than the limit: the sorting kernel. Ranks on different kernels work together (a row's pushed
    keys, counts and checksum are the same set)."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    gen = torch.Generator(device="cuda")
    gen.manual_seed(23)
    lens = [0, 1, 63, 130, 1500, 2049, 3000, 20000, 70000]
    rows = _make_rows("normal", lens, gen)
    stats = _run_owned(ks, 8, rows, 512, False, checked=True, push_first=limits, shuffle=gen)
    assert all(s[3] == 0 for s in stats), "spin timeout"
    assert all(s[1] == 0 for s in stats), "epoch ticket not reset"


@skip_no_sm90
@pytest.mark.parametrize("world, local_k", [(8, 512), (2, 128)])
def test_key_shard_push_first_writes_the_rows_of_the_sorting_kernel(world, local_k):
    """Paged output with the empty-row flags, as the Helix indexer calls it: the push-first kernel writes the same
    rows, counts and flags as the sorting one-kernel merge, entry by entry, with a missing page among the kept
    entries; 2 ranks of 128 keys take the exact re-selection, whose winners go past the first ``local_k``
    entries of a row."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    gen = torch.Generator(device="cuda")
    gen.manual_seed(world * 31 + local_k)
    lens = [0, 1, 130, 131, 2049, 3000, 20000, 20001, 70000, 70000]
    rows = _make_rows("hotspot", lens, gen)
    R = len(rows)
    width = max(-(-max(lens) // (TPB * world)) * TPB, 4)
    need = ks.KeyShardTopKMerge.bytes_needed(R, K, world, local_k, width)
    pages = width // TPB
    page_stride, layer_base = 93 * TPB, 17 * TPB
    req_idx = (torch.arange(R, device="cuda") // 2).int()
    tables = []
    for _ in range(world):
        table = torch.randperm(4096, device="cuda", generator=gen)[: (R // 2) * pages].int()
        table = table.view(R // 2, pages).contiguous()
        table[2, 0] = -1  # a missing page of the third request
        tables.append(table)
    results = []
    for push_first in (0, R):
        bufs = [torch.zeros(need, dtype=torch.uint8, device="cuda") for _ in range(world)]
        merges = [
            ks.KeyShardTopKMerge(
                bufs,
                r,
                R,
                K,
                width,
                local_k=local_k,
                max_spin=1 << 26,
                pdl=False,
                checked=True,
                push_first_rows=push_first,
            )
            for r in range(world)
        ]
        assert all(m.pushes_first(R) == bool(push_first) for m in merges)
        streams = [torch.cuda.Stream() for _ in range(world)]
        # The same candidate order for both kernels.
        order = torch.Generator(device="cuda")
        order.manual_seed(5)
        for _ in range(2):  # both receive slots
            outs = [torch.full((R, K), -7, dtype=torch.int32, device="cuda") for _ in range(world)]
            counts = [torch.full((R,), -7, dtype=torch.int32, device="cuda") for _ in range(world)]
            flags = [
                torch.full((R + 1,), 2, dtype=torch.uint8, device="cuda") for _ in range(world)
            ]
            packed = []
            for r in range(world):
                logits = merges[r].local_logits[:R]
                logits.fill_(-1.0)
                cand = torch.full((R, local_k), -1, dtype=torch.int32, device="cuda")
                row_lens = torch.zeros(R, dtype=torch.int32, device="cuda")
                for i, s in enumerate(rows):
                    pos = _local_positions(s.numel(), r, world)
                    logits[i, : pos.numel()] = s[pos]
                    row_lens[i] = pos.numel()
                    sel = _top(s[pos], torch.arange(pos.numel(), device="cuda"), local_k)
                    cand[i, : sel.numel()] = sel.int()
                    cand[i] = cand[i][torch.randperm(local_k, device="cuda", generator=order)]
                packed.append((cand, row_lens))
            torch.cuda.synchronize()
            for r in range(world):
                with torch.cuda.stream(streams[r]):
                    merges[r].pack_merge_owned(
                        *packed[r],
                        outs[r],
                        counts[r],
                        flags[r].view(torch.bool),
                        (req_idx, tables[r], page_stride, layer_base),
                    )
            for stream in streams:
                stream.synchronize()
            results.append((outs, counts, flags))
        stats = [m.stats() for m in merges]
        assert all(s[3] == 0 for s in stats), "spin timeout"
        assert all(s[1] == 0 for s in stats), "epoch ticket not reset"
        if local_k * world < K:
            assert stats[0][2] > 0, "the exact re-selection did not run"
    # results: the two calls of the sorting kernel, then the two calls of the push-first kernel.
    for call in range(2):
        (outs_a, counts_a, flags_a), (outs_b, counts_b, flags_b) = results[call], results[2 + call]
        for r in range(world):
            assert torch.equal(outs_a[r], outs_b[r]), f"call {call} rank {r}: rows"
            assert torch.equal(counts_a[r], counts_b[r]), f"call {call} rank {r}: counts"
            assert torch.equal(flags_a[r], flags_b[r]), f"call {call} rank {r}: flags"
            assert int(flags_b[r][R]) == 2, f"call {call} rank {r}: wrote past the rows"
        assert sum(int(c.sum()) for c in counts_b) == sum(min(K, n) for n in lens)
    # The missing page is hit, and (2 ranks) some row keeps more than local_k entries.
    assert any(
        bool(
            ((outs_b[r][4:6] < 0) & (torch.arange(K, device="cuda") < counts_b[r][4:6, None])).any()
        )
        for r in range(world)
    )
    if local_k * world < K:
        assert max(int(c.max()) for c in counts_b) > local_k


@skip_no_sm90
def test_key_shard_push_first_alternates_with_the_sorting_kernel():
    """One workspace whose row count goes back and forth across the limit, as the steps of a server do: the two
    kernels share the receive slots and the epoch."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    world, local_k, rows_max, limit = 8, 512, 8, 4
    gen = torch.Generator(device="cuda")
    gen.manual_seed(77)
    lens = [70000, 130, 20000, 3000, 0, 2049, 1500, 63]
    rows = _make_rows("normal", lens, gen)
    width = max(-(-max(lens) // (TPB * world)) * TPB, 4)
    need = ks.KeyShardTopKMerge.bytes_needed(rows_max, K, world, local_k, width)
    bufs = [torch.zeros(need, dtype=torch.uint8, device="cuda") for _ in range(world)]
    merges = [
        ks.KeyShardTopKMerge(
            bufs,
            r,
            rows_max,
            K,
            width,
            local_k=local_k,
            max_spin=1 << 26,
            pdl=False,
            checked=True,
            push_first_rows=limit,
        )
        for r in range(world)
    ]
    streams = [torch.cuda.Stream() for _ in range(world)]
    want = []
    for r in range(world):
        per_row = []
        for s in rows:
            sel = _top(s, torch.arange(s.numel(), device="cuda"), K)
            mine = sel[(sel // TPB) % world == r]
            per_row.append(sorted(((mine // TPB) // world * TPB + mine % TPB).tolist()))
        want.append(per_row)
    kernels = []
    for call, R in enumerate((2, 6, 4, 8, 1, 5, 3, 3, 7, 2)):
        kernels.append(merges[0].pushes_first(R))
        assert kernels[-1] == (R <= limit)
        # Other rows of the batch every call: a slot never holds what the call before left in it.
        picks = [(3 * call + i) % len(rows) for i in range(R)]
        packed = []
        for r in range(world):
            logits = merges[r].local_logits[:R]
            logits.fill_(-1.0)
            cand = torch.full((R, local_k), -1, dtype=torch.int32, device="cuda")
            row_lens = torch.zeros(R, dtype=torch.int32, device="cuda")
            for i, q in enumerate(picks):
                pos = _local_positions(rows[q].numel(), r, world)
                logits[i, : pos.numel()] = rows[q][pos]
                row_lens[i] = pos.numel()
                sel = _top(rows[q][pos], torch.arange(pos.numel(), device="cuda"), local_k)
                cand[i, : sel.numel()] = sel.int()
                cand[i] = cand[i][torch.randperm(local_k, device="cuda", generator=gen)]
            packed.append((cand, row_lens))
        outs = [torch.full((R, K), -7, dtype=torch.int32, device="cuda") for _ in range(world)]
        counts = [torch.full((R,), -7, dtype=torch.int32, device="cuda") for _ in range(world)]
        flags = [torch.full((R + 1,), 2, dtype=torch.uint8, device="cuda") for _ in range(world)]
        torch.cuda.synchronize()
        for r in range(world):
            with torch.cuda.stream(streams[r]):
                merges[r].pack_merge_owned(
                    *packed[r], outs[r], counts[r], flags[r].view(torch.bool)
                )
        for stream in streams:
            stream.synchronize()
        for r in range(world):
            for i, q in enumerate(picks):
                c = int(counts[r][i])
                assert outs[r][i, :c].tolist() == want[r][q], f"call {call} rank {r} row {i}"
                assert bool((outs[r][i, c:] == -1).all()), f"call {call} rank {r} row {i}: padding"
                assert int(flags[r][i]) == (c == 0), f"call {call} rank {r} row {i}: flag"
            assert int(flags[r][R]) == 2, f"call {call} rank {r}: wrote past the rows"
    # Both directions of the change were taken.
    changes = list(zip(kernels, kernels[1:]))
    assert (True, False) in changes and (False, True) in changes
    stats = [m.stats() for m in merges]
    assert all(s[3] == 0 for s in stats), "spin timeout"
    assert all(s[1] == 0 for s in stats), "epoch ticket not reset"


@skip_no_sm90
def test_key_shard_push_first_needs_buffers_16_bytes_apart():
    """The push-first kernel stores two keys (16 bytes) at a time into every rank's buffer. A rank that sees the
    buffer of a peer 8 bytes off keeps the sorting kernel."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    world, local_k, R, width = 2, 512, 4, 256
    need = ks.KeyShardTopKMerge.bytes_needed(R, K, world, local_k, width)
    assert need % 16 == 0
    block = torch.zeros(2 * need + 16, dtype=torch.uint8, device="cuda")

    def merge(peer_offset):
        bufs = [block[:need], block[need + peer_offset : 2 * need + peer_offset]]
        return ks.KeyShardTopKMerge(
            bufs, 0, R, K, width, local_k=local_k, pdl=False, checked=True, push_first_rows=R
        )

    apart_16 = merge(0)
    assert apart_16.push_first_rows == R and apart_16.pushes_first(R)
    apart_8 = merge(8)
    assert apart_8.push_first_rows == 0 and not apart_8.pushes_first(R)
    assert apart_8.fuses(R)


@skip_no_sm90
def test_key_shard_push_first_gives_up_with_empty_rows():
    """A push-first merge whose peers never publish stops after ``max_spin`` polls: every row keeps nothing."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    world, local_k, R, width = 2, 512, 3, 4096
    need = ks.KeyShardTopKMerge.bytes_needed(R, K, world, local_k, width)
    bufs = [torch.zeros(need, dtype=torch.uint8, device="cuda") for _ in range(world)]
    merge = ks.KeyShardTopKMerge(
        bufs,
        0,
        R,
        K,
        width,
        local_k=local_k,
        max_spin=2000,
        pdl=False,
        checked=True,
        push_first_rows=R,
    )
    scores = torch.randn(R, width, device="cuda")
    merge.local_logits[:R] = scores
    lens = torch.full((R,), width, dtype=torch.int32, device="cuda")
    local = torch.topk(scores, local_k, dim=1).indices.int().contiguous()
    out = torch.full((R, K), -7, dtype=torch.int32, device="cuda")
    count = torch.full((R,), -7, dtype=torch.int32, device="cuda")
    empty = torch.zeros(R, dtype=torch.bool, device="cuda")
    assert merge.pushes_first(R)
    merge.pack_merge_owned(local, lens, out, count, empty)
    torch.cuda.synchronize()
    assert bool((out == -1).all()) and bool((count == 0).all()) and bool(empty.all())
    assert merge.stats()[3] == R


def test_key_shard_push_first_switch(monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    name = "TRTLLM_DSA_HELIX_KEY_SHARD_PUSH_FIRST_MAX_ROWS"
    monkeypatch.delenv(name, raising=False)
    assert ks.key_shard_push_first_rows() == 0
    monkeypatch.setenv(name, "12")
    assert ks.key_shard_push_first_rows() == 12
    monkeypatch.setenv(name, "0")
    assert ks.key_shard_push_first_rows() == 0
    for bad in ("-1", "on"):
        monkeypatch.setenv(name, bad)
        with pytest.raises(ValueError):
            ks.key_shard_push_first_rows()


@skip_no_sm90
def test_key_shard_push_first_applies_to_the_checked_one_kernel_merge_only():
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    world, local_k, R, width = 2, 512, 80, 256
    need = ks.KeyShardTopKMerge.bytes_needed(R, K, world, local_k, width)
    bufs = [torch.zeros(need, dtype=torch.uint8, device="cuda") for _ in range(world)]

    def merge(**kwargs):
        return ks.KeyShardTopKMerge(bufs, 0, R, K, width, local_k=local_k, pdl=False, **kwargs)

    with pytest.raises(AssertionError, match="only a checked merge"):
        merge(push_first_rows=8)
    off = merge(checked=True)
    assert off.push_first_rows == 0 and not off.pushes_first(6)
    on = merge(checked=True, push_first_rows=12)
    assert on.pushes_first(1) and on.pushes_first(12) and not on.pushes_first(13)
    assert not on.pushes_first(0)
    # Never past the rows the one kernel serves.
    wide = merge(checked=True, push_first_rows=1000)
    assert wide.push_first_rows == ks.KEY_SHARD_FUSED_MAX_ROWS
    assert wide.pushes_first(ks.KEY_SHARD_FUSED_MAX_ROWS)
    assert not wide.pushes_first(ks.KEY_SHARD_FUSED_MAX_ROWS + 1)
    # Unsorted rows keep the kernel that writes them.
    on.sorted_rows = False
    assert not on.pushes_first(6)


def test_key_shard_checked_publish_switch(monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    monkeypatch.delenv("TRTLLM_DSA_HELIX_KEY_SHARD_CHECKED", raising=False)
    assert not ks.key_shard_checked_publish()
    monkeypatch.setenv("TRTLLM_DSA_HELIX_KEY_SHARD_CHECKED", "1")
    assert ks.key_shard_checked_publish()
    monkeypatch.setenv("TRTLLM_DSA_HELIX_KEY_SHARD_CHECKED", "0")
    assert not ks.key_shard_checked_publish()


@skip_no_sm90
def test_key_shard_merge_owned_more_rows_than_sms():
    """A full batch: more decode rows than SMs (and than a wave of the merge grid), short and long rows mixed."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    gen = torch.Generator(device="cuda")
    gen.manual_seed(7)
    rows = torch.cuda.get_device_properties(0).multi_processor_count + 8
    lens = ([0, 1, 63, 130, 700, 2049, 5000] * rows)[:rows]
    stats = _run_owned(ks, 8, _make_rows("normal", lens, gen), 512, owner_rows=False, calls=1)
    assert all(s[3] == 0 for s in stats), "spin timeout"
    assert all(s[1] == 0 for s in stats), "epoch ticket not reset"


@skip_no_sm90
@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("local_k", [512, 32])
def test_key_shard_merge_owned_paged(world, local_k):
    """``merge_owned`` with ``paged`` (and ``empty``, as the Helix indexer calls it): the kept entries as
    paged-pool indices, i.e. the local token indices of a plain ``merge_owned`` put through the Top-K remap
    kernel (page of the row's request * page stride + layer base + token in page, ``-1`` for a missing page),
    on both the candidate path and the exact re-selection (2 ranks, or ``local_k`` 32)."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks
    from tensorrt_llm._torch.attention.backends.sparse.dsa.kernels import (
        triton_convert_req_index_to_global_index,
    )

    gen = torch.Generator(device="cuda")
    gen.manual_seed(world * 31 + local_k)
    # Two rows per request, as two verify rows of one sequence.
    lens = [0, 1, 130, 131, 2049, 3000, 20000, 20001, 70000, 70000]
    rows = _make_rows("hotspot", lens, gen)
    R = len(rows)
    width = max(-(-max(lens) // (TPB * world)) * TPB, 4)
    need = ks.KeyShardTopKMerge.bytes_needed(R, K, world, local_k, width)
    bufs = [torch.zeros(need, dtype=torch.uint8, device="cuda") for _ in range(world)]
    merges = [
        ks.KeyShardTopKMerge(bufs, r, R, K, width, local_k=local_k, max_spin=1 << 20, pdl=False)
        for r in range(world)
    ]
    pages = width // TPB
    page_stride, layer_base = 93 * TPB, 17 * TPB
    req_idx = (torch.arange(R, device="cuda") // 2).int()
    tables = []
    for r in range(world):
        table = torch.randperm(4096, device="cuda", generator=gen)[: (R // 2) * pages].int()
        table = table.view(R // 2, pages).contiguous()
        table[2, 0] = -1  # a missing page of the third request
        tables.append(table)
    local = [torch.full((R, K), -7, dtype=torch.int32, device="cuda") for _ in range(world)]
    paged = [torch.full((R, K), -7, dtype=torch.int32, device="cuda") for _ in range(world)]
    counts = [torch.full((2, R), -7, dtype=torch.int32, device="cuda") for _ in range(world)]
    flag_bytes = [torch.full((R + 1,), 2, dtype=torch.uint8, device="cuda") for _ in range(world)]
    for call, outs in enumerate((local, paged)):
        for r in range(world):
            logits = merges[r].local_logits[:R]
            logits.fill_(-1.0)
            cand = torch.full((R, local_k), -1, dtype=torch.int32, device="cuda")
            row_lens = torch.zeros(R, dtype=torch.int32, device="cuda")
            for i, s in enumerate(rows):
                pos = _local_positions(s.numel(), r, world)
                logits[i, : pos.numel()] = s[pos]
                row_lens[i] = pos.numel()
                sel = _top(s[pos], torch.arange(pos.numel(), device="cuda"), local_k)
                cand[i, : sel.numel()] = sel.int()
            merges[r].pack(cand, row_lens)
        for r in range(world):
            if call:
                merges[r].merge_owned(
                    outs[r],
                    counts[r][call],
                    flag_bytes[r].view(torch.bool),
                    (req_idx, tables[r], page_stride, layer_base),
                )
            else:
                merges[r].merge_owned(outs[r], counts[r][call])
    stats = [m.stats() for m in merges]
    assert all(s[3] == 0 for s in stats), "spin timeout"
    if local_k * world < K:
        assert stats[0][2] > 0, "the exact re-selection did not run"
    kept_any = 0
    for r in range(world):
        assert torch.equal(counts[r][0], counts[r][1])
        assert torch.equal(flag_bytes[r][:R], (counts[r][1] == 0).to(torch.uint8)), f"rank {r}"
        assert int(flag_bytes[r][R]) == 2
        # The remap the backend runs on token indices (dsa/kernels.py, the integers of the C++ remap).
        want = triton_convert_req_index_to_global_index(
            req_idx,
            tables[r],
            local[r],
            TPB,
            K,
            stride_factor=page_stride,
            layer_id=layer_base // TPB,
        ).view(R, K)
        assert torch.equal(paged[r], want), f"rank {r}"
        kept_any += int((local[r] >= 0).sum())
    assert kept_any == sum(min(K, n) for n in lens)
    # The missing page is hit: some kept entry of the third request maps to -1.
    assert any(bool(((local[r][4:6] >= 0) & (paged[r][4:6] < 0)).any()) for r in range(world))


def test_helix_noop_rows_flags():
    """Which mask the Helix combine reads: the merge-written rows only for the rows of the call that wrote them
    and only when they also cover the rows without local KV, and never rows left over from another producer, an
    earlier Top-K call or an earlier step."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata as Meta,
    )

    meta = SimpleNamespace(
        num_contexts=1,
        num_generations=0,
        _helix_num_rows=7,
        _helix_rows_set=False,
        _helix_rows_empty_count=0,
        _helix_rows_empty_cover_zero_kv=False,
        helix_row_kv_lens_cuda=torch.tensor([9, 0, 3, 0, 5, 1, 2], dtype=torch.int32),
        # Deliberately not "lens == 0": shows which buffer a mask comes from.
        helix_row_empty_cuda=torch.tensor([False, True, True, True, False, False, False]),
    )
    from_counts = [True, False, True, False, False, False]
    from_flags = [True, True, True, False, False, False]

    # Nothing written yet.
    assert Meta.helix_sparse_empty_rows(meta, 6) is None
    assert Meta.helix_gen_noop_rows(meta, 6) is None
    assert Meta.helix_sparse_row_empty_out(meta, 6).data_ptr() == (
        meta.helix_row_empty_cuda[1:].data_ptr()
    )

    # Counts only: the empty rows come from the counts, and the caller still adds its zero-KV mask.
    Meta.mark_helix_sparse_row_lens_set(meta)
    assert Meta.helix_sparse_empty_rows(meta, 6).tolist() == from_counts
    assert Meta.helix_gen_noop_rows(meta, 6) is None

    # Counts and flags, rows not bounded by the Helix KV bounds: the flags replace only the count compare.
    Meta.mark_helix_sparse_row_lens_set(meta, num_empty_rows=6)
    assert Meta.helix_sparse_empty_rows(meta, 6).tolist() == from_flags
    assert Meta.helix_sparse_empty_rows(meta, 4).tolist() == from_flags[:4]
    assert Meta.helix_gen_noop_rows(meta, 6) is None

    # Bounded rows: the flags are the whole mask of exactly those rows, read without a kernel.
    Meta.mark_helix_sparse_row_lens_set(meta, num_empty_rows=6, covers_zero_kv=True)
    noop = Meta.helix_gen_noop_rows(meta, 6)
    assert noop.data_ptr() == meta.helix_row_empty_cuda[1:].data_ptr() and noop.shape == (6,)
    # A call with another row count is not the call the flags were written for.
    assert Meta.helix_gen_noop_rows(meta, 5) is None
    assert Meta.helix_gen_noop_rows(meta, 7) is None
    # Rows beyond the flagged ones are compared by their counts.
    Meta.mark_helix_sparse_row_lens_set(meta, num_empty_rows=3, covers_zero_kv=True)
    assert Meta.helix_sparse_empty_rows(meta, 6).tolist() == from_counts
    # covers_zero_kv means nothing without the flags.
    Meta.mark_helix_sparse_row_lens_set(meta, covers_zero_kv=True)
    assert Meta.helix_gen_noop_rows(meta, 6) is None

    # The next Top-K call takes the whole-mask claim back and keeps the flags of the kept counts.
    Meta.mark_helix_sparse_row_lens_set(meta, num_empty_rows=6, covers_zero_kv=True)
    Meta.invalidate_helix_noop_rows(meta)
    assert Meta.helix_gen_noop_rows(meta, 6) is None
    assert Meta.helix_sparse_empty_rows(meta, 6).tolist() == from_flags

    # A producer that writes only the lengths invalidates earlier flags.
    Meta.mark_helix_sparse_row_lens_set(meta, num_empty_rows=6, covers_zero_kv=True)
    Meta.set_helix_sparse_row_lens(meta, torch.tensor([[3, -1], [-1, -1]], dtype=torch.int32))
    assert meta.helix_row_kv_lens_cuda.tolist() == [9, 1, 0, 0, 5, 1, 2]
    assert Meta.helix_gen_noop_rows(meta, 2) is None
    assert Meta.helix_sparse_empty_rows(meta, 2).tolist() == [False, True]

    # A new step starts without rows and without flags.
    Meta.mark_helix_sparse_row_lens_set(meta, num_empty_rows=6, covers_zero_kv=True)
    Meta._prepare_helix_sparse_rows(meta, None)
    assert meta._helix_num_rows == 0 and meta._helix_rows_empty_count == 0
    assert meta._helix_rows_empty_cover_zero_kv is False


def test_helix_paged_remap_arguments():
    """``Indexer._helix_paged_remap``: the merge's paged arguments from the TopK paged_remap's, and None (the
    remap kernel then runs as before) without them or with request indices the merge kernel cannot read."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer

    table = torch.zeros(3, 8, dtype=torch.int32)
    req = torch.zeros(12, dtype=torch.int32)

    def paged(remap, req_idx, rows=12):
        indexer = SimpleNamespace(_decode_paged_remap=lambda metadata: remap)
        metadata = SimpleNamespace(
            _cached_req_idx_gen=req_idx, key_shard_merge=SimpleNamespace(tokens_per_block=TPB)
        )
        return Indexer._helix_paged_remap(indexer, metadata, rows)

    # (block table, tokens per block, page stride, layer offset) -> layer base in tokens.
    got = paged((table, TPB, 93 * TPB, 17), req)
    assert got[0] is req and got[1] is table and got[2:] == (93 * TPB, 17 * TPB)
    assert paged(None, req) is None
    assert paged((table, TPB, 93 * TPB, 17), None) is None
    assert paged((table, 32, 93 * 32, 17), req) is None
    assert paged((table, TPB, 93 * TPB, 17), req.long()) is None
    assert paged((table, TPB, 93 * TPB, 17), torch.zeros(24, dtype=torch.int32)[::2]) is None
    assert paged((table, TPB, 93 * TPB, 17), req, rows=13) is None


@skip_no_sm90
def test_key_shard_owner_rows_serve_token_indices_only():
    """The owner-row merge writes token indices and counts; it rejects the two outputs of the plain merge
    before any launch."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks

    world, rows, width = 2, 4, 256
    need = ks.KeyShardTopKMerge.bytes_needed(rows, K, world, 512, width)
    bufs = [torch.zeros(need, dtype=torch.uint8, device="cuda") for _ in range(world)]
    merge = ks.KeyShardTopKMerge(bufs, 0, rows, K, width, local_k=512, owner_rows=True, pdl=False)
    out = torch.empty((rows, K), dtype=torch.int32, device="cuda")
    counts = torch.empty((rows,), dtype=torch.int32, device="cuda")
    flags = torch.zeros(rows, dtype=torch.bool, device="cuda")
    req = torch.zeros(rows, dtype=torch.int32, device="cuda")
    table = torch.zeros((1, width // TPB), dtype=torch.int32, device="cuda")
    with pytest.raises(AssertionError, match="owner-row"):
        merge.merge_owned(out, counts, flags)
    with pytest.raises(AssertionError, match="owner-row"):
        merge.merge_owned(out, counts, None, (req, table, TPB, 0))
    assert merge.stats() == [0, 0, 0, 0]


@pytest.mark.parametrize(
    "helix, num_gen, rows, capacity, ragged, spec_bounds, expected_next_n",
    [
        # Helix merges at every batch size that fits the workspace ...
        (True, 1, 6, 384, False, True, 6),
        (True, 64, 384, 384, False, True, 6),
        (True, 3, 3, 384, False, False, 1),
        # ... and leaves the step to merge_helix_topk otherwise.
        (True, 65, 390, 384, False, True, 0),
        (True, 4, 24, 384, True, True, 0),
        (True, 4, 22, 384, False, True, 0),
        (True, 4, 24, 384, False, False, 0),
        # The TP path keeps its batch floor.
        (False, 10, 60, 384, False, True, 0),
    ],
)
def test_key_shard_step_gate(helix, num_gen, rows, capacity, ragged, spec_bounds, expected_next_n):
    """``_prepare_key_shard_decode``: which decode steps take the key-sharded merge."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata,
    )

    meta = SimpleNamespace(
        is_ragged_verify=ragged,
        enable_helix=helix,
        num_generations=num_gen,
        num_ctx_tokens=0,
        num_tokens=rows,
        key_shard_next_n=-1,
        key_shard_row_lens=torch.empty(capacity, dtype=torch.int32),
        helix_spec_row_kv_lens=lambda n: torch.empty(n) if spec_bounds else None,
    )
    DSAtrtllmAttentionMetadata._prepare_key_shard_decode(meta, None)
    assert meta.key_shard_next_n == expected_next_n


@pytest.mark.parametrize(
    "k31, role, env, expected",
    [
        # Unset: only a Kimi K3.1 generation server of a disaggregated deployment.
        (True, "generation", None, True),
        (True, "context", None, False),
        (True, None, None, False),  # aggregated serving
        (False, "generation", None, False),
        # The env forces it either way.
        (False, "generation", "1", True),
        (True, "context", "1", True),
        (True, "generation", "0", False),
    ],
)
def test_helix_key_shard_enabled(monkeypatch, k31, role, env, expected):
    from tensorrt_llm._torch.attention.backends.sparse.dsa import helix_key_shard as hks
    from tensorrt_llm._torch.attention.backends.sparse.dsa import params

    monkeypatch.setattr(params, "_KIMI_K31_DSA", k31)
    for name, value in (("TRTLLM_DISAGG_ROLE", role), (hks.HELIX_KEY_SHARD_ENV, env)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert hks.helix_key_shard_enabled() is expected


def test_helix_verify_score_comparison_ignores_ties():
    """The debug cross-check's score comparison: equal for two valid selections that break a tie differently,
    different when one selection keeps a worse key, with a tolerance for scores from two kernels."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.helix_key_shard import (
        count_score_mismatches,
        count_set_mismatches,
        kept_scores,
    )

    # Two ranks, one row, top-3 of 4 keys per rank. Scores: rank 0 [5, 3, 3, 1], rank 1 [4, 3, 0, 0];
    # the global top-3 is {5, 4, 3} and three keys tie at 3.
    logits = [torch.tensor([[5.0, 3.0, 3.0, 1.0]]), torch.tensor([[4.0, 3.0, 0.0, 0.0]])]
    pick_a = [torch.tensor([[0, 1, -1]]), torch.tensor([[0, -1, -1]])]  # the 3 from rank 0
    pick_b = [torch.tensor([[0, -1, -1]]), torch.tensor([[0, 1, -1]])]  # the 3 from rank 1
    # Keeps the 1 instead of a 3.
    pick_bad = [torch.tensor([[0, 3, -1]]), torch.tensor([[0, -1, -1]])]

    def scores(picks):
        return torch.stack([kept_scores(lg, rows) for lg, rows in zip(logits, picks)])

    assert count_set_mismatches(pick_a[0], pick_b[0])[0] == 1  # the index sets differ on rank 0
    assert count_score_mismatches(scores(pick_a), scores(pick_b)) == 0
    assert count_score_mismatches(scores(pick_a), scores(pick_bad)) == 1
    assert count_score_mismatches(scores(pick_a), scores(pick_bad), tolerance=2.5) == 0
    # A selection that keeps fewer keys differs however large the tolerance.
    short = [torch.tensor([[0, -1, -1]]), torch.tensor([[0, -1, -1]])]
    assert count_score_mismatches(scores(pick_a), scores(short), tolerance=100.0) == 1


@skip_no_cute_topk
@pytest.mark.parametrize("kernel", ["radix", "gvr", "gvr_nondet"])
@pytest.mark.parametrize("batch", ["one_row", "one_sequence", "above_sm_count"])
def test_helix_local_topk_matches_reference(batch, kernel, monkeypatch):
    """The Helix local Top-L keeps each row's largest scores: for one row, one sequence (6 rows) and more rows
    than SMs (the radix kernel's other occupancy variant), for empty, short and full rows, a run of equal scores
    across the cut-off, and scores read from rows that are wider than the scored width (the merge workspace).
    Eagerly, and from a CUDA graph replayed on new scores and lengths.

    ``kernel``: the choice of TRTLLM_DSA_HELIX_LOCAL_TOPK. The self-sampling engine takes the calls of up to its
    row limit, the radix kernel the others (checked by counting the engine's launches); which of equal scores is
    kept is free.
    """
    from tensorrt_llm._torch.attention.backends.sparse.dsa import helix_key_shard
    from tensorrt_llm._torch.attention.backends.sparse.dsa.helix_key_shard import (
        helix_local_topk,
        helix_local_topk_runs_alone,
        kept_scores,
        reference_local_topk,
    )
    from tensorrt_llm._torch.kernels.blackwell.top_k import (
        gvr_topk_decode_self_sampling_host as host,
    )

    row_limit = 48
    monkeypatch.setattr(helix_key_shard, "_LOCAL_TOPK", kernel)
    monkeypatch.setattr(helix_key_shard, "_LOCAL_TOPK_GVR_MAX_ROWS", row_limit)
    engine_launches = []
    run_varlen = host.run_varlen

    def counted_run_varlen(*args, **kwargs):
        engine_launches.append(1)
        return run_varlen(*args, **kwargs)

    monkeypatch.setattr(host, "run_varlen", counted_run_varlen)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows = {"one_row": 1, "one_sequence": 6, "above_sm_count": sms + 1}[batch]
    gen = torch.Generator(device="cuda")
    gen.manual_seed(rows)
    width, stride, local_k = 16448, 16640, 512
    workspace = torch.empty(rows + 1, stride, device="cuda")
    logits = workspace[:rows, :width]
    row_lens = torch.empty(rows, dtype=torch.int32, device="cuda")
    out = torch.empty((rows, local_k), dtype=torch.int32, device="cuda")

    def fill():
        workspace.copy_(torch.randn(workspace.shape, device="cuda", generator=gen))
        lens = [0, 1, 511, 513, width][:rows]
        if rows > len(lens):
            lens += torch.randint(
                0, width + 1, (rows - len(lens),), device="cuda", generator=gen
            ).tolist()
        # The last row: 100 scores near 20, then 3000 equal scores that straddle the 512th place.
        lens[-1] = width
        logits[-1, :3000] = 7.0
        logits[-1, 3000:3100] += 20.0
        row_lens.copy_(torch.tensor(lens, dtype=torch.int32, device="cuda"))
        out.fill_(2**30)

    def check():
        want = reference_local_topk(logits, row_lens, local_k)
        kept = out >= 0
        assert ((out == -1) | kept).all()
        assert torch.equal(kept.sum(1), row_lens.clamp(max=local_k).long())
        assert (out < row_lens[:, None]).all()
        order = torch.where(kept, out, torch.full_like(out, 2**30)).sort(dim=1).values
        assert (
            (order[:, 1:] != order[:, :-1]) | (order[:, 1:] == 2**30)
        ).all()  # no position twice
        assert torch.equal(
            kept_scores(logits, out).sort(dim=1, descending=True).values,
            kept_scores(logits, want).sort(dim=1, descending=True).values,
        )

    on_engine = kernel != "radix" and rows <= row_limit
    assert helix_local_topk_runs_alone(logits, local_k) == on_engine
    # The warm-up behind that answer launches the engine once per band: counted from here.
    engine_launches.clear()
    fill()
    helix_local_topk(logits, row_lens, out)
    check()
    assert len(engine_launches) == int(on_engine)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert helix_local_topk_runs_alone(logits, local_k) == on_engine
        helix_local_topk(logits, row_lens, out)
    assert len(engine_launches) == 2 * int(on_engine)
    for _ in range(2):
        fill()
        graph.replay()
        check()


@skip_no_cute_topk
def test_helix_local_topk_unwarmed_geometry_stays_on_radix_in_a_graph(monkeypatch):
    """A geometry that first shows up while a CUDA graph is being captured runs on the radix kernel in that
    graph, and the caller is told so (its query projection keeps its place behind the score kernel). The next
    eager call warms the engine up and runs on it."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import helix_key_shard
    from tensorrt_llm._torch.attention.backends.sparse.dsa.helix_key_shard import (
        helix_local_topk,
        helix_local_topk_runs_alone,
        kept_scores,
        reference_local_topk,
    )
    from tensorrt_llm._torch.kernels.blackwell.top_k import (
        gvr_topk_decode_self_sampling_host as host,
    )

    monkeypatch.setattr(helix_key_shard, "_LOCAL_TOPK_GVR_MAX_ROWS", 12)
    monkeypatch.setattr(helix_key_shard, "_LOCAL_TOPK_GVR_WARM", set())
    monkeypatch.setattr(helix_key_shard, "_LOCAL_TOPK_GVR_FAILED", set())
    engine_launches = []
    run_varlen = host.run_varlen

    def counted_run_varlen(*args, **kwargs):
        engine_launches.append(1)
        return run_varlen(*args, **kwargs)

    monkeypatch.setattr(host, "run_varlen", counted_run_varlen)

    rows, width, local_k = 6, 8192, 512
    gen = torch.Generator(device="cuda")
    gen.manual_seed(3)
    logits = torch.randn(rows, width, device="cuda", generator=gen)
    row_lens = torch.tensor([0, 1, 511, 513, 4000, width], dtype=torch.int32, device="cuda")
    out = torch.full((rows, local_k), 2**30, dtype=torch.int32, device="cuda")

    def check():
        want = reference_local_topk(logits, row_lens, local_k)
        assert torch.equal((out >= 0).sum(1), row_lens.clamp(max=local_k).long())
        assert torch.equal(
            kept_scores(logits, out).sort(dim=1, descending=True).values,
            kept_scores(logits, want).sort(dim=1, descending=True).values,
        )

    # The radix kernel of this geometry is compiled before the capture.
    monkeypatch.setattr(helix_key_shard, "_LOCAL_TOPK", "radix")
    helix_local_topk(logits, row_lens, out)
    check()

    monkeypatch.setattr(helix_key_shard, "_LOCAL_TOPK", "gvr")
    out.fill_(2**30)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert not helix_local_topk_runs_alone(logits, local_k)
        helix_local_topk(logits, row_lens, out)
    graph.replay()
    check()
    assert not engine_launches

    out.fill_(2**30)
    assert helix_local_topk_runs_alone(logits, local_k)
    # The warm-up launched the engine once per band: counted from here.
    engine_launches.clear()
    helix_local_topk(logits, row_lens, out)
    check()
    assert len(engine_launches) == 1


def test_helix_local_topk_choice(monkeypatch):
    """TRTLLM_DSA_HELIX_LOCAL_TOPK: ``radix`` when unset, ``<kernel>[:<max rows>]`` otherwise."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import helix_key_shard

    monkeypatch.delenv(helix_key_shard.HELIX_LOCAL_TOPK_ENV, raising=False)
    assert helix_key_shard._read_local_topk() == ("radix", 12)
    for raw, want in (
        ("gvr", ("gvr", 12)),
        ("gvr:12", ("gvr", 12)),
        (" GVR_NONDET:96 ", ("gvr_nondet", 96)),
        ("radix", ("radix", 12)),
    ):
        monkeypatch.setenv(helix_key_shard.HELIX_LOCAL_TOPK_ENV, raw)
        assert helix_key_shard._read_local_topk() == want
    for raw in ("fast", "gvr:many", "gvr:-1", "radix:x"):
        monkeypatch.setenv(helix_key_shard.HELIX_LOCAL_TOPK_ENV, raw)
        with pytest.raises(ValueError):
            helix_key_shard._read_local_topk()


def test_self_sampling_engine_takes(monkeypatch):
    """The self-sampling engine takes fp32 scores in float4-aligned rows of up to its row limit. With the
    default kernel it is never asked, so no call runs alone."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import helix_key_shard

    takes = helix_key_shard._self_sampling_takes
    scores = torch.zeros(12, 1024)
    monkeypatch.setattr(helix_key_shard, "_LOCAL_TOPK_GVR_MAX_ROWS", 12)
    assert takes(scores)
    assert takes(scores[:1])
    assert not takes(torch.zeros(13, 1024))  # more rows than the limit
    assert not takes(scores.double())  # not fp32
    assert not takes(torch.zeros(12, 1026)[:, :1024])  # row stride not a multiple of 4
    assert not takes(scores[:, ::2])  # not contiguous within a row

    monkeypatch.setattr(helix_key_shard, "_LOCAL_TOPK", "radix")
    assert not helix_key_shard.helix_local_topk_runs_alone(scores, 512)


def test_key_shard_local_k():
    from tensorrt_llm._torch.attention.backends.sparse.dsa.key_shard import key_shard_local_k

    # About 4x the fair share of a 2048 Top-K, within [256, 512].
    assert key_shard_local_k(2048, 8) == 512
    assert key_shard_local_k(2048, 16) == 512
    assert key_shard_local_k(2048, 32) == 256
    assert key_shard_local_k(2048, 64) == 256


def test_key_shard_local_count():
    from tensorrt_llm._torch.attention.backends.sparse.dsa.key_shard import key_shard_local_count

    for world in (1, 2, 8, 16):
        n = torch.arange(0, 5000, 7)
        total = sum(key_shard_local_count(n, r, world) for r in range(world))
        assert torch.equal(total, n)
        for r in range(world):
            expect = torch.tensor(
                [int(((torch.arange(int(x)) // TPB) % world == r).sum()) for x in n]
            )
            assert torch.equal(key_shard_local_count(n, r, world), expect)


@skip_no_sm90
@pytest.mark.parametrize("world", [2, 8, 16])
@pytest.mark.parametrize("next_n", [1, 4, 7, 8])
def test_key_shard_prepare_rows(world, next_n):
    from tensorrt_llm._torch.attention.backends.sparse.dsa.key_shard import (
        key_shard_local_count,
        key_shard_prepare_rows,
    )

    gen = torch.Generator(device="cuda")
    gen.manual_seed(world * 10 + next_n)
    seqs, width = 13, 2048
    kv_lens = torch.randint(
        next_n, width * TPB, (seqs,), device="cuda", generator=gen, dtype=torch.int32
    )
    kv_lens[0], kv_lens[1] = next_n, TPB * world * 3 + 5
    table = torch.randint(
        -1, 1 << 20, (seqs + 3, width), device="cuda", generator=gen, dtype=torch.int32
    )
    local_width = -(-width // world)
    for rank in range(world):
        local_table = torch.full((seqs + 2, local_width), -7, dtype=torch.int32, device="cuda")
        ctx = torch.zeros(seqs + 2, dtype=torch.int32, device="cuda")
        rows = torch.zeros((seqs + 2) * next_n, dtype=torch.int32, device="cuda")
        key_shard_prepare_rows(
            kv_lens, table[1 : seqs + 1], local_table, ctx, rows, rank, world, next_n
        )
        want_ctx = key_shard_local_count(kv_lens.long(), rank, world).int()
        offs = torch.arange(1 - next_n, 1, device="cuda")
        want_rows = key_shard_local_count(
            (kv_lens.long()[:, None] + offs[None, :]).reshape(-1), rank, world
        ).int()
        assert torch.equal(ctx[:seqs], want_ctx)
        assert torch.equal(rows[: seqs * next_n], want_rows)
        want_table = table[1 : seqs + 1, rank::world].clamp(min=0)
        for s in range(seqs):
            c = -(-int(want_ctx[s]) // TPB)
            assert torch.equal(local_table[s, :c], want_table[s, :c])
            assert bool((local_table[s, c:] == -7).all())
