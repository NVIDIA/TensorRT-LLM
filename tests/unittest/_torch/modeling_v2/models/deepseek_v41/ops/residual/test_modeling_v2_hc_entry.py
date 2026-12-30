# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`hc_entry`: the stream entry's hc copies and pre-mix in one launch, bit for bit the engine's three ops on every cell,
NaN payloads and signed zeros included."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual import hc_entry as he

DEV = "cuda"
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="SM103 / SM107 (the op's ARCHS)",
)


def _h(n: int, d: int, seed: int, dtype=torch.bfloat16) -> torch.Tensor:
    g = torch.Generator(device=DEV).manual_seed(seed)
    h = torch.randn(n, d, generator=g, device=DEV).to(dtype)
    if n and dtype in (torch.bfloat16, torch.float16) and d >= 3:
        bits = h.view(torch.int16)
        bits[0, 0] = 0x7FC1  # a NaN with a payload
        bits[0, 1] = -0x8000  # -0.0
        bits[0, 2] = 0x0001  # the smallest subnormal
    return h


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.element_size() == 2:
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    return torch.equal(a, b)


@pytest.mark.parametrize("cell", he.hc_entry.CELLS, ids=[c.why[:40] for c in he.hc_entry.CELLS])
def test_certified_cells(cell):
    n, hc, d = cell.spec["n"], cell.spec["hc"], cell.spec["d"]
    h = _h(n, d, 7 + n)
    he.hc_entry.is_valid(h, hc)
    x, pre = he.hc_entry(h, hc)
    torch.cuda.synchronize()
    rx, rpre = he.hc_entry.reference(h, hc)
    assert _same(x, rx), "the hc copies are not the engine's bits"
    assert _same(pre, rpre), "the entry pre-mix is not the engine's"
