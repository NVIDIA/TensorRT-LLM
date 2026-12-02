# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Eagle3 drafter fc fork's release of the first draft input by a device counter instead of a stream join
(``kernels/m3_fc_wait``)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.m3_fc_wait import (
    MAX_SPINS,
    fc_wait_kernel,
)


class M3FcWait(OpWrapper):
    """One thread, queued on the current stream after the fused verify: it lets its successor (the first draft input)
    launch, waits for its own predecessor, then spins until ``counts[0]`` (int64 [3]: forks counted on the fork's stream
    after their fc) reaches ``counts[1] + 1``; it stores that target into ``counts[1]`` (forks waited for) and, when the
    spin bound ``spins`` ran out first, adds one to ``counts[2]`` (overruns) instead of hanging the step.

    Ordering only: the successor reads the fork's output after the fork's bump; no value the model computes changes.
    """

    ARCHS = frozenset({Arch.SM_107})

    # The states the fused verify of the sm_107 tp8 Eagle3 worker queues it in: the fork's bump already landed (the
    # usual case), the fork counted ahead of a later wait, and a bump that never comes (a broken fork / wait pairing).
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the first step: the fork counted, the wait releases at once",
            spec=dict(forks=1, waited=0),
        ),
        Cell(
            why="a later step: the fork's eighth bump, the eighth wait",
            spec=dict(forks=8, waited=7),
        ),
        Cell(
            why="no bump: the spin bound runs out and an overrun is counted",
            spec=dict(forks=0, waited=0, spins=1000),
        ),
    )

    note = """
    Integer counters only: `reference` must match exactly. Whether the successor really waits for a fork running on
    another stream (eagerly and on CUDA-graph replays) is a property of the launch order, tested with the kernel
    (`kernels/test_modeling_v2_m3_fc_wait.py`).
    """

    def __call__(self, counts: torch.Tensor, spins: int = MAX_SPINS) -> None:
        # pyrefly: ignore [unexpected-keyword]
        fc_wait_kernel[(1,)](counts, MAX_SPINS=spins, num_warps=1, launch_pdl=True)

    def reference(self, counts: torch.Tensor, spins: int = MAX_SPINS) -> torch.Tensor:
        """The counters after the call, from ``counts`` before it (the fork's counter does not move meanwhile)."""
        out = counts.clone()
        target = out[1] + 1
        out[2] += (out[0] < target).to(out.dtype)
        out[1] = target
        return out

    def is_valid(self, counts: torch.Tensor, spins: int = MAX_SPINS) -> None:
        # The kernel reads and writes counts[0..2] as int64 words with no bound.
        assert counts.dtype == torch.int64 and counts.numel() >= 3 and counts.is_contiguous(), (
            "counts must be a contiguous int64 [3] buffer"
        )


m3_fc_wait = M3FcWait()
