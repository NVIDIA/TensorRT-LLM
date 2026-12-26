# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for `csa2_output_prefetch` (side-stream L2 prefetch of O-A / O-B weights during fused decode)."""

import pytest
import torch
from _v41_util import DEV

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_output_prefetch import (  # noqa: E501
    csa2_output_prefetch,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="CSA2 output weight prefetch targets SM103 (GB300)",
)


@pytest.mark.parametrize(
    "cell", csa2_output_prefetch.CELLS, ids=[c.why[:48] for c in csa2_output_prefetch.CELLS]
)
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(csa2_output_prefetch)
    rows = cell.spec["rows"]
    o_a = torch.empty(8, 1024, 4096, dtype=torch.float8_e4m3fn, device=DEV)
    o_b = torch.empty(5120, 8192, dtype=torch.float8_e4m3fn, device=DEV)
    ctas = csa2_output_prefetch.ctas(rows, o_a, o_b)
    assert ctas > 0
    start, done = torch.cuda.Event(), torch.cuda.Event()
    start.record()
    got = csa2_output_prefetch(o_a, o_b, ctas, start, done)
    torch.cuda.current_stream().wait_event(done)
    ref = csa2_output_prefetch.reference(o_a, o_b, ctas, start, done)
    torch.cuda.current_stream().wait_event(done)
    assert got is True and ref is True


def test_ctas_bounds() -> None:
    o_a = torch.empty(8, 1024, 4096, dtype=torch.float8_e4m3fn, device=DEV)
    o_b = torch.empty(5120, 8192, dtype=torch.float8_e4m3fn, device=DEV)
    assert csa2_output_prefetch.ctas(0, o_a, o_b) == 0
    assert csa2_output_prefetch.ctas(65, o_a, o_b) == 0
    assert csa2_output_prefetch.ctas(32, o_a, o_b) > 0
