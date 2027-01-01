# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The polled top-k reduce of a MegaMoE launch with ``topk_reduce=False`` on one SM107 GPU: each cell's landed plane
reduces to its plain-torch reference bit for bit."""

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_polled_reduce import (  # noqa: E402
    megamoe_polled_reduce,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="the polled reduce of the SM107 generation-phase MegaMoE kernel",
)


def _landed_plane(cell):
    s = cell.spec
    rows, top_k, hidden, experts = s["rows"], s["top_k"], s["hidden"], s["num_experts"]
    gen = gen_for(cell)
    ids = torch.randint(0, experts, (rows, top_k), generator=gen, device=DEV, dtype=torch.int32)
    dropped = torch.rand(rows, top_k, generator=gen, device=DEV) < s["dropped"]
    ids = torch.where(dropped, torch.full_like(ids, -1), ids)
    values = (torch.randn(rows, top_k, hidden, generator=gen, device=DEV) * 0.5).to(torch.bfloat16)
    cells = (values.view(torch.int16) ^ -1).view(torch.bfloat16)
    # a dropped slot is never written
    cells[dropped] = torch.zeros(hidden, dtype=torch.bfloat16, device=DEV)
    return cells.contiguous(), ids.contiguous(), experts, dropped


@pytest.mark.parametrize(
    "cell", megamoe_polled_reduce.CELLS, ids=[c.why[:48] for c in megamoe_polled_reduce.CELLS]
)
def test_megamoe_polled_reduce_cells(cell, certifying):  # noqa: F811
    certifying(megamoe_polled_reduce)
    cells, ids, experts, dropped = _landed_plane(cell)
    ref = megamoe_polled_reduce.reference(cells.clone(), ids, experts)
    out = torch.empty(cells.shape[0], cells.shape[2], dtype=torch.bfloat16, device=DEV)
    y = megamoe_polled_reduce(cells, ids, experts, out)
    torch.cuda.synchronize()
    assert y.data_ptr() == out.data_ptr() and y.shape == ref.shape
    assert torch.equal(y.view(torch.int16), ref.view(torch.int16))
    assert not bool(cells.view(torch.int16)[~dropped].any()), (
        "a routed cell was left for the next launch"
    )
