# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`nonfinite_flags_any_rank`, the TP group's exchange of the non-finite verify-row flags of the tep8 and tep16
targets: every rank gets the OR over the group, as the all-gather."""

import functools

import pytest
import torch

from tensorrt_llm._torch.distributed.ll_allgather import LowLatencyAllGather
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_ll_allgather import (
    nonfinite_flags_any_rank,
)
from tensorrt_llm._torch.speculative.interface import _flag_nonfinite_rows
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

NRANKS = 8
ROWS, HIDDEN = 6, 4096
SHARD_BYTES = 1 << 12


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {3: [(0, float("nan"))]},
        {0: [(5, float("inf"))], 7: [(2, float("-inf")), (5, float("nan"))]},
    ],
    ids=["finite", "one_rank_nan", "two_ranks"],
)
def test_every_rank_flags_the_rows_any_rank_flags(bad):
    size = LowLatencyAllGather.buffer_bytes(NRANKS, SHARD_BYTES)
    buffers = [torch.zeros(size // 8, dtype=torch.int64, device="cuda") for _ in range(NRANKS)]
    ptrs = [b.data_ptr() for b in buffers]
    gathers = [LowLatencyAllGather(r, NRANKS, ptrs, SHARD_BYTES) for r in range(NRANKS)]
    streams = [torch.cuda.Stream() for _ in range(NRANKS)]
    gen = torch.Generator(device="cpu").manual_seed(len(bad))
    rows = [
        torch.randn(ROWS, HIDDEN, generator=gen).to(torch.bfloat16).cuda() for _ in range(NRANKS)
    ]
    want = torch.zeros(ROWS, dtype=torch.bool, device="cuda")
    for rank, cells in bad.items():
        for row, value in cells:
            rows[rank][row, 17] = value
            want[row] = True
    # Load the other kernels first: a lazy module load blocks the host while rank 0's gather spins.
    words = _flag_nonfinite_rows(rows[0]).to(torch.int32).view(1, -1)
    words.repeat(1, NRANKS).view(NRANKS, -1).any(dim=0)
    torch.cuda.synchronize()
    # Consecutive steps alternate the gather's slots.
    for _ in range(3):
        torch.cuda.synchronize()
        outs = []
        for rank in range(NRANKS):
            mapping = Mapping(world_size=NRANKS, tp_size=NRANKS, rank=rank)
            exchange = functools.partial(nonfinite_flags_any_rank, gathers[rank])
            with torch.cuda.stream(streams[rank]):
                outs.append(_flag_nonfinite_rows(rows[rank], mapping, exchange))
        torch.cuda.synchronize()
        for got in outs:
            assert torch.equal(got, want)
