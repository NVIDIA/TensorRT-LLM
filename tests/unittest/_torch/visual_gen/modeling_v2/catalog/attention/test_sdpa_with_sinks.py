# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.sdpa_with_sinks import (
    sdpa_with_sinks,
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="certified on SM100",
)
@pytest.mark.parametrize("cell", sdpa_with_sinks.CELLS, ids=lambda cell: cell.why)
def test_sdpa_with_sinks(cell):
    rows, heads = cell.spec["rows"], cell.spec["heads"]
    generator = torch.Generator(device="cuda").manual_seed(19)
    q, k, v = [
        torch.randn((1, rows, heads, 128), device="cuda", dtype=torch.bfloat16, generator=generator)
        for _ in range(3)
    ]
    sinks = torch.linspace(2, 10, heads, device="cuda")
    sdpa_with_sinks.is_valid(q, k, v, sinks, scale=128**-0.5)
    output = sdpa_with_sinks(q, k, v, sinks, scale=128**-0.5)
    expected = sdpa_with_sinks.reference(q, k, v, sinks, scale=128**-0.5)
    torch.testing.assert_close(output, expected, rtol=0.02, atol=0.02)
