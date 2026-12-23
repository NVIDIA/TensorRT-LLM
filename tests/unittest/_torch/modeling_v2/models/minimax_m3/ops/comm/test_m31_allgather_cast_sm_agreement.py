# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rank agreement that lets the verify-logits multicast gather run on GPUs with fewer SMs than MAX_GRID.

`allgather_cast.same_on_every_rank` builds an equality check from a boolean all-ranks agreement.
`allgather_cast.sm_count_agreed` applies it to the SM count capped at MAX_GRID, the count that `pick_grid` reads.
Threads stand in for the ranks: each `agree` call waits for every rank and returns the AND of their flags.

CPU only.
"""

import threading
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.distributed import ops as dist_ops
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.comm import allgather_cast

pytestmark = pytest.mark.cpu_only


class _Ranks:
    """``world`` threads that stand in for ranks: ``agree`` returns the AND of every rank's flag, in lockstep."""

    def __init__(self, world: int):
        self.world = world
        self.flags = [False] * world
        self.calls = [0] * world
        self.barrier = threading.Barrier(world, timeout=30)

    def agree(self, rank: int, flag: bool) -> bool:
        self.calls[rank] += 1
        self.flags[rank] = bool(flag)
        self.barrier.wait()
        result = all(self.flags)
        self.barrier.wait()
        return result

    def run(self, fn):
        """``fn(rank)`` on every rank at the same time; the results in rank order."""
        results = [None] * self.world
        errors = []

        def body(rank):
            try:
                results[rank] = fn(rank)
            except Exception as exc:  # The test thread raises it again below.
                errors.append(exc)
                self.barrier.abort()

        threads = [threading.Thread(target=body, args=(rank,)) for rank in range(self.world)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        return results


def _same_on_every_rank(values, bits):
    """Every rank's answer, and every rank's count of ``agree`` calls."""
    ranks = _Ranks(len(values))

    def ask(rank):
        return allgather_cast.same_on_every_rank(
            lambda flag: ranks.agree(rank, flag), values[rank], bits
        )

    return ranks.run(ask), ranks.calls


@pytest.mark.parametrize(
    "values, same",
    [
        ([148, 148, 148, 148], True),
        ([0, 0], True),
        ([255, 255], True),
        ([148, 148, 152, 148], False),
        ([5, 4], False),
        ([256, 256], False),  # Out of range on every rank: not known to be equal.
        ([-1, -1], False),
        ([148, 256], False),
    ],
)
def test_same_on_every_rank(values, same):
    answers, calls = _same_on_every_rank(values, bits=8)
    assert answers == [same] * len(values)
    # A collective: every rank makes the same calls, whatever its value.
    assert len(set(calls)) == 1


def test_same_on_every_rank_on_every_pair_of_small_values():
    for first in range(-1, 9):
        for second in range(-1, 9):
            answers, calls = _same_on_every_rank((first, second), bits=3)
            want = first == second and 0 <= first < 8
            assert answers == [want, want], (first, second)
            assert calls[0] == calls[1], (first, second)


@pytest.mark.parametrize(
    "sms, max_grid, same",
    [
        ([148, 148, 148, 148], 152, True),  # Fewer SMs than MAX_GRID, the same count on every rank.
        ([160, 152, 200, 152], 152, True),  # Every rank at MAX_GRID or above.
        ([148, 152, 148, 148], 152, False),
        ([148, 148, 132, 148], 152, False),
        ([151, 152], 152, False),
        ([148, 160], 128, True),  # Both counts capped at a smaller MAX_GRID.
    ],
)
def test_sm_count_agreed_compares_the_count_capped_at_max_grid(monkeypatch, sms, max_grid, same):
    ranks = _Ranks(len(sms))
    monkeypatch.setattr(dist_ops, "_get_mnnvl_workspace_comm", lambda mapping: mapping.tp_rank)
    monkeypatch.setattr(dist_ops, "_mnnvl_workspace_all_succeeded", ranks.agree)

    def ask(rank):
        return allgather_cast.sm_count_agreed(SimpleNamespace(tp_rank=rank), sms[rank], max_grid)

    assert ranks.run(ask) == [same] * len(sms)
    assert len(set(ranks.calls)) == 1
