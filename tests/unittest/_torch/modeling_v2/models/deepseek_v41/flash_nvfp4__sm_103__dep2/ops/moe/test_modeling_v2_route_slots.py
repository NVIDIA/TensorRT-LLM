# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Count the logical picks and check the slots after an expert migration; without logits, the counts of a step
whose padding rows carry expert id -1 are the counts with logits."""

import pytest
import torch

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__dep2.ops.moe.route_slots import (  # noqa: E501
    route_slots,
)
from tensorrt_llm._torch.moe.fused_moe.moe_warmup_placement import RouteCounters


def _route_inputs(spec):
    """(logits, ids, row bound) of a cell; a `padding` cell's trailing rows have zero logits and expert id -1."""
    rows, experts, pad = spec["rows"], 384, spec.get("padding", 0)
    if pad:
        gen = torch.Generator(device="cuda").manual_seed(rows)
        logits = torch.randn((rows, experts), generator=gen, device="cuda")
        ids = torch.randint(0, experts, (rows, 6), generator=gen, device="cuda", dtype=torch.int32)
        logits[rows - pad :].zero_()
        ids[rows - pad :] = -1
        return logits, ids, -1
    logits = torch.ones((rows, experts), device="cuda")
    logits[2].zero_()
    ids = torch.arange(rows * 6, dtype=torch.int32, device="cuda").view(rows, 6) % experts
    ids[1].fill_(-1)
    return logits, ids, rows - 2


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 DEP2",
)
@pytest.mark.parametrize("cell", route_slots.CELLS, ids=[c.why for c in route_slots.CELLS])
def test_route_slots(cell, certifying):  # noqa: F811
    certifying(route_slots)
    s = cell.spec
    logits, ids, bound = _route_inputs(s)
    table = torch.arange(384, dtype=torch.int32, device="cuda").roll(192)
    if s.get("padding"):
        forms = (logits, None)
    else:
        forms = (logits if s.get("logits", True) else None,)
    for lg in forms:
        hist = torch.zeros_like(table)
        flag = hist.new_ones(1)
        counters = RouteCounters(hist, flag, hist.new_full((1,), bound), None, 0)
        ref = counters._replace(hist=hist.clone())
        for active in (1, 0):
            flag.fill_(active)
            expected = route_slots.reference(ids, lg, table, ref)
            result = route_slots(ids, lg, table, counters)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            torch.testing.assert_close(hist, ref.hist, rtol=0, atol=0)
