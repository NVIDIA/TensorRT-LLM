# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`csa2_local_window` (the shared-bank window copy, a row copy) on every architecture its ModelCores run it on: its
cells bit for bit against the reference. The shared-stage helpers are `test_modeling_v2_csa2_shared_stage`'s."""

import pytest
import torch
from _v41_util import DEV, gen_for
from test_modeling_v2_csa2_shared_stage import W, _ids, _step, _swa_pool

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_shared_stage import (  # noqa: E501
    csa2_local_window,
    csa2_shared_plan,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="SM103 / SM107",
)


@pytest.mark.parametrize("cell", csa2_local_window.CELLS, ids=_ids(csa2_local_window.CELLS))
def test_local_window_cells(cell, certifying):  # noqa: F811
    certifying(csa2_local_window)
    s, gen = cell.spec, gen_for(cell)
    segs, pos, rid, *_ = _step(s["reqs"])
    plan = csa2_shared_plan(segs, len(s["reqs"]), pos, rid, None, W, 1)
    pool, table = _swa_pool(len(s["reqs"]), gen, s.get("unmapped", False))
    local = torch.randint(
        0, 256, (plan.local_rows, 528), generator=gen, device=DEV, dtype=torch.uint8
    )
    want_local, want_pool = csa2_local_window.reference(local, pool, table, plan.hist, plan.keep)
    with validating(csa2_local_window):
        csa2_local_window(local, pool, table, plan.hist, plan.keep)
    assert torch.equal(local, want_local) and torch.equal(pool, want_pool)
