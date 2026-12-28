# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for ops/moe/moe_front_router_nvfp4__decode.

Per cell: the logits are within one bf16 ulp of each row's largest |logit| of the exact
product, and the NVFP4 codes and scales are bitwise `fp4_quantize(x, gs, 16, False, False)`.
A captured cell also replays the graph over two inputs.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.moe_front_router_nvfp4__decode import (  # noqa: E501
    moe_front_router_nvfp4 as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "moe_front_router_nvfp4 requires a CUDA device"

DEV = "cuda"
_BF16_ULP = 2.0**-8


def _operands(rows: int, seed: int, experts: int, hidden: int):
    """bf16 rows whose 16-column blocks span many octaves (one zero block), a router and the
    experts' input scale."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    nb = hidden // 16
    x = torch.randn(rows, hidden, device=DEV, generator=g)
    octaves = torch.randint(-12, 6, (rows, nb, 1), device=DEV, generator=g).float()
    x = (x.reshape(rows, nb, 16) * torch.exp2(octaves)).reshape(rows, hidden)
    x[0, :16] = 0.0
    router = 0.02 * torch.randn(experts, hidden, device=DEV, generator=g)
    gs = torch.tensor([448.0 * 6.0 / 40.0], dtype=torch.float32, device=DEV)
    return x.to(torch.bfloat16).contiguous(), router.to(torch.bfloat16).contiguous(), gs


def _check(x, router, gs, logits, xq, xsf, label: str) -> None:
    exact = x.double() @ router.double().t()
    rowmax = exact.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    err = ((logits.double() - exact) / rowmax).abs().max().item()
    assert err <= _BF16_ULP, f"{label}: logits {err / _BF16_ULP:.3f} bf16 ulp off"
    want_q, want_s = fp4_quantize(x, gs, 16, False, False)
    assert torch.equal(xq, want_q.view(torch.uint8)), f"{label}: e2m1 codes"
    assert torch.equal(xsf, want_s.reshape(-1).view(torch.uint8)), f"{label}: scales"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811 — fixture by name
    certifying(op)
    rows = cell.spec["rows"]
    experts, hidden = cell.spec["router"]
    seed = zlib.crc32(cell.why.encode())
    x, router, gs = _operands(rows, seed, experts, hidden)
    logits, xq, xsf = op(x, router, gs)
    ref_logits, ref_q, ref_s = op.reference(x, router, gs)
    _check(x, router, gs, logits, xq, xsf, cell.why[:44])
    near = ((logits.float() - ref_logits.float()).abs()).max().item()
    assert near <= _BF16_ULP * ref_logits.float().abs().max().item() + 1e-6
    assert torch.equal(xq, ref_q.view(torch.uint8))
    assert torch.equal(xsf, ref_s.reshape(-1).view(torch.uint8))
    if not cell.spec["capture"]:
        return
    static = x.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        op(static, router, gs)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = op(static, router, gs)
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(outs, (logits, xq, xsf)):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8)), "first replay"
    x2, _, _ = _operands(rows, seed + 1, experts, hidden)
    static.copy_(x2)
    graph.replay()
    torch.cuda.synchronize()
    _check(x2, router, gs, *[o.clone() for o in outs], label=f"{cell.why[:44]} (second replay)")
