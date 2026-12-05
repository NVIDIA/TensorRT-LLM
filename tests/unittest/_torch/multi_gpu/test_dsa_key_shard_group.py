# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The key-sharded DSA Top-K merge of a Helix group on real peers: every rank's own winners of the exact global
Top-K, with the flag publish and with the checked publish (one kernel for few rows, two kernels for more).

On one GPU the ranks' kernels run in turn and every row is complete when a merge first reads it. Only on real
peers does a merge poll while another rank's stores are still arriving, which is where a publish protocol has to
hold."""

import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm
from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = pytest.mark.threadleak(enabled=False)

# Four ranks send LOCAL_K keys each: with K below their total, a row needs the exact re-selection from the local
# scores only when one rank holds more than LOCAL_K of its Top-K, which these scores do not produce.
K, LOCAL_K, TPB = 1024, 512, 64
LOCAL_LEN = 4096
ROUNDS = 6


@torch.inference_mode()
def _group_merge(world: int, checked: bool, row_counts, push_first: int = 0):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    dev = torch.device("cuda")
    try:
        from tensorrt_llm._torch.attention.backends.sparse.dsa import key_shard as ks
        from tensorrt_llm._torch.attention.backends.sparse.dsa.helix_key_shard import (
            reference_local_topk,
        )

        mapping = Mapping(world_size=world, tp_size=world, rank=rank)
        merge = ks.get_key_shard_merge(
            mapping,
            max(row_counts),
            K,
            LOCAL_LEN,
            LOCAL_K,
            pdl=False,
            checked=checked,
            push_first_rows=push_first,
        )
        pages = LOCAL_LEN // TPB
        # An identity page table: the paged-pool index of a local token is the token index itself.
        block_table = torch.arange(pages, dtype=torch.int32, device=dev).view(1, pages).contiguous()
        pos = torch.arange(LOCAL_LEN, device=dev)
        # Page g of a sequence lives on rank g % world as its local page g // world.
        gidx = torch.stack(
            [((pos // TPB) * world + w) * TPB + pos % TPB for w in range(world)]
        ).reshape(-1)
        by_index = torch.argsort(gidx)
        for rows in row_counts:
            assert merge.fuses(rows) == (checked and rows <= ks.KEY_SHARD_FUSED_MAX_ROWS)
            assert merge.pushes_first(rows) == (merge.fuses(rows) and rows <= push_first)
            req_idx = torch.zeros(rows, dtype=torch.int32, device=dev)
            for it in range(ROUNDS):
                scores, lens = [], []
                for w in range(world):
                    gen = torch.Generator(device=dev).manual_seed(100003 * it + 131 * rows + w)
                    scores.append(torch.randn(rows, LOCAL_LEN, device=dev, generator=gen))
                    n = torch.randint(
                        LOCAL_LEN // 2, LOCAL_LEN + 1, (rows,), device=dev, generator=gen
                    ).int()
                    if it % 3 == 2:
                        n[0] = 0  # a row no rank holds a key for
                    lens.append(n)
                merge.local_logits[:rows, :LOCAL_LEN] = scores[rank]
                local = reference_local_topk(
                    merge.local_logits[:rows, :LOCAL_LEN], lens[rank], LOCAL_K
                ).contiguous()
                out = torch.full((rows, K), -7, dtype=torch.int32, device=dev)
                count = torch.full((rows,), -7, dtype=torch.int32, device=dev)
                empty = torch.zeros(rows, dtype=torch.bool, device=dev)
                merge.pack_merge_owned(
                    local, lens[rank], out, count, empty, (req_idx, block_table, TPB, 0)
                )
                torch.cuda.synchronize()
                # The kernels' order: score descending, then the smaller global token index.
                masked = torch.stack(
                    [
                        scores[w].masked_fill(pos[None, :] >= lens[w][:, None], float("-inf"))
                        for w in range(world)
                    ],
                    1,
                ).reshape(rows, world * LOCAL_LEN)
                total = torch.stack(lens, 1).sum(1)
                for r in range(rows):
                    k = min(K, int(total[r]))
                    kept = torch.zeros(world * LOCAL_LEN, dtype=torch.bool, device=dev)
                    if k:
                        order = by_index[
                            torch.sort(masked[r][by_index], descending=True, stable=True).indices
                        ]
                        kept[order[:k]] = True
                    want = torch.nonzero(kept.view(world, LOCAL_LEN)[rank]).flatten().int()
                    c = int(count[r])
                    assert c == want.numel(), f"rank {rank} rows {rows} round {it} row {r}"
                    assert torch.equal(out[r, :c], want) and bool((out[r, c:] == -1).all())
                    assert bool(empty[r]) == (c == 0)
        stats = merge.stats()
        assert stats[2] == 0 and stats[3] == 0, f"fallback rows / spin timeouts: {stats}"
    except Exception:
        traceback.print_exc()
        raise
    return True


@pytest.mark.skipif(
    torch.cuda.device_count() < 4 or not MnnvlMemory.supports_mnnvl(),
    reason="needs 4 GPUs with an MNNVL workspace",
)
@pytest.mark.parametrize("publish", ["flag", "checked", "push_first"])
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_key_shard_merge_owned_on_real_peers(mpi_pool_executor, publish):
    world = mpi_pool_executor.num_workers
    from tensorrt_llm._torch.attention.backends.sparse.dsa.key_shard import KEY_SHARD_FUSED_MAX_ROWS

    # Few rows, the most one kernel serves, and the first count the pack and the merge serve as two kernels.
    row_counts = (6, KEY_SHARD_FUSED_MAX_ROWS, KEY_SHARD_FUSED_MAX_ROWS + 2)
    if publish == "push_first":
        # The push-first kernel up to 12 rows: the 6-row calls take it, the others the sorting kernels, and the
        # group goes back to it after them.
        row_counts += (6,)
    args = (world, publish != "flag", row_counts, 12 if publish == "push_first" else 0)
    results = mpi_pool_executor.map(_group_merge, *zip(*[args] * world))
    assert all(results)
