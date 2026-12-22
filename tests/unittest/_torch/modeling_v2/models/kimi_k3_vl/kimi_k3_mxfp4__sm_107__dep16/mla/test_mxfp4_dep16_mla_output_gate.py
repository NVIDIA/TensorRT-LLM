# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MLA output gate (``ops/mla/mla_output_gate``) over its cells, bit for bit against the op's reference (ATen's
``o * g.sigmoid()`` rounding; NaN equals NaN). The chain build reads ready slots, writes a sentinel-filled slot and
must store no -0.0."""

import pytest
import torch
from _mla_dep16_inputs import DV, H, driven_here, generator, no_sentinel

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.mla.mla_output_gate import (  # noqa: E501
    mla_output_gate,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402

pytestmark = pytest.mark.skipif(not driven_here(mla_output_gate), reason="mla_output_gate.ARCHS")

N = H * DV
NEG_ZERO = -32768  # bf16 -0.0 as int16, the FGS sentinel
EDGE = [0.0, -0.0, 1.0, -1.0, 8.0, -8.0, 16.0, -16.0, 20.0, -20.0, 40.0, -40.0, 80.0, -80.0, 87.0, -87.0, 88.0,
        -88.0, 89.0, -89.0, 100.0, -100.0, 103.0, -103.0, 104.0, -104.0, 200.0, -200.0, 1e-30, -1e-30, 3e38, -3e38,
        float("inf"), float("-inf"), float("nan")]  # fmt: skip


def _inputs(spec, gen):
    rows = spec["rows"]
    if spec["values"] == "random":
        o = torch.randn(rows, N, generator=gen, device="cuda").to(torch.bfloat16)
        g = (torch.randn(rows, N, generator=gen, device="cuda") * 4).to(torch.bfloat16)
        return no_sentinel(o), no_sentinel(g)
    if spec["values"] == "every_gate":
        every = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        g = torch.cat([every, torch.zeros(rows * N - every.numel(), dtype=torch.bfloat16)])
        g = g.view(rows, N).cuda()
        return torch.randn(rows, N, generator=gen, device="cuda").to(torch.bfloat16), g
    if spec["values"] == "edge":
        edge = torch.tensor(EDGE, dtype=torch.bfloat16, device="cuda")
        o = torch.randn(rows, N, generator=gen, device="cuda").to(torch.bfloat16)
        o[1] = float("inf")
        return o, edge.repeat(N // len(EDGE) + 1)[:N].view(1, N).repeat(rows, 1)
    # Products that round to -0.0 from inputs without -0.0 (the chain build's inputs never hold the sentinel).
    tiny = torch.tensor(
        [-1e-38, -1e-30, -1e-20, -3e-39, -9.2e-41], dtype=torch.bfloat16, device="cuda"
    )
    o = torch.randn(rows, N, generator=gen, device="cuda").to(torch.bfloat16)
    g = (torch.randn(rows, N, generator=gen, device="cuda") * 4).to(torch.bfloat16)
    o[0], g[0] = -1.0, -200.0
    o[1], g[1] = tiny.repeat(N // len(tiny) + 1)[:N], -100.0
    o[2], g[2] = o[2].abs().neg(), -90.0
    return no_sentinel(o), no_sentinel(g)


@pytest.mark.parametrize("cell", mla_output_gate.CELLS, ids=[c.why for c in mla_output_gate.CELLS])
@torch.no_grad()
def test_certified_cells(cell) -> None:
    spec = cell.spec
    o, g = _inputs(spec, generator(cell.why))
    out = torch.full_like(o, -0.0) if spec["fgs"] else None
    with validating(mla_output_gate):
        got = mla_output_gate(o, g, out, spec["fgs"])
    want = mla_output_gate.reference(o, g, out, spec["fgs"])
    got_bits, want_bits = got.view(torch.int16), want.view(torch.int16)
    if spec["fgs"]:
        assert got.data_ptr() == out.data_ptr()
        assert not bool((got_bits == NEG_ZERO).any()), "the producer build stored the -0.0 sentinel"
        want_bits = torch.where(want_bits == NEG_ZERO, torch.zeros_like(want_bits), want_bits)
    same = (got_bits == want_bits) | (torch.isnan(got) & torch.isnan(want))
    assert bool(same.all()), f"{int((~same).sum())} elements differ from the reference"
