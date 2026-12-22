# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Each routed expert is computed exactly once, including when its active replica changes on replay."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_replica_slots import (
    ergo_replica_slots as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_replica_slots_on_graph_replay(cell, certifying):  # noqa: F811
    certifying(op)
    n = cell.spec["tokens"]
    t = torch.arange(n, device="cuda")[:, None]
    k = torch.arange(8, device="cuda")[None, :]
    ids = (32 * k + (3 * t + k) % 32).int().contiguous()
    for rank in range(8):
        op(ids, rank)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [op(ids, rank) for rank in range(8)]
    if cell.spec["skew"]:
        ids.copy_(224 + (31 - 7 * t - k) % 32)
    else:
        ids.copy_(32 * k + (5 * t - k) % 32)
    graph.replay()
    written = torch.zeros_like(ids)
    for rank, slots in enumerate(outputs):
        assert torch.equal(slots, op.reference(ids, rank))
        local = slots < 64
        expert = torch.where(slots < 32, 32 * rank + slots, 32 * ((rank - 1) % 8) + slots - 32)
        assert torch.equal(expert[local], ids[local])
        written += local
    assert torch.all(written == 1)
    if cell.spec["skew"]:
        assert ((outputs[0] == 63) & (ids == 255)).any()
