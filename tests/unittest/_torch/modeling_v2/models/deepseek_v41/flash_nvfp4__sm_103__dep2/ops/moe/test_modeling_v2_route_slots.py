# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Count the logical picks and check the slots after an expert migration."""

import pytest
import torch

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__dep2.ops.moe.route_slots import (  # noqa: E501
    route_slots,
)
from tensorrt_llm._torch.moe.fused_moe.moe_warmup_placement import RouteCounters


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 DEP2",
)
@pytest.mark.parametrize("cell", route_slots.CELLS, ids=[c.why for c in route_slots.CELLS])
def test_route_slots(cell, certifying):  # noqa: F811
    certifying(route_slots)
    rows, experts = cell.spec["rows"], 384
    logits = torch.ones((rows, experts), device="cuda")
    logits[2].zero_()
    ids = torch.arange(rows * 6, dtype=torch.int32, device="cuda").view(rows, 6) % experts
    ids[1].fill_(-1)
    table = torch.arange(experts, dtype=torch.int32, device="cuda").roll(192)
    hist = torch.zeros_like(table)
    flag = hist.new_ones(1)
    counters = RouteCounters(hist, flag, hist.new_full((1,), rows - 2), None, 0)
    ref = counters._replace(hist=hist.clone())
    for active in (1, 0):
        flag.fill_(active)
        expected = route_slots.reference(ids, logits, table, ref)
        result = route_slots(ids, logits, table, counters)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(hist, ref.hist, rtol=0, atol=0)
