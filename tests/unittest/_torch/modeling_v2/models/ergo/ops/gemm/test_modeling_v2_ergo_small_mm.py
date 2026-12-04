# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the ergo_small_mm entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.gemm.ergo_small_mm import ergo_small_mm as op

__extra_import_path__ = ["../../../.."]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "ergo_small_mm requires a CUDA device"

BF16 = torch.bfloat16

# A bf16 output against an fp32-accumulated product rounded to bf16. Two fp32 accumulations of
# the same products in different orders differ by some tens of fp32 ulp, far below one bf16
# step, so the outputs agree to the bit unless a value sits that close to a bf16 rounding
# boundary: there they land one step apart, at most 2 ulp of the row's largest value. An
# accumulation in bf16, the mistake this band is here to catch, is hundreds of ulp away.
ELEMENT_ULP = 2.0
RMS_ULP = 0.5


def _seed(text: str) -> int:
    return zlib.crc32(text.encode()) % 2**31


def _operands(m: int, k: int, n: int, seed: int):
    """bf16 `x` `[M, K]` and a stored `[N, K]` weight's column-major `.t()`, as a ModelCore passes it."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, generator=g, device="cuda").to(BF16)
    stored = (0.02 * torch.randn(n, k, generator=g, device="cuda")).to(BF16)
    return x, stored.t()


def _report(label: str, out: torch.Tensor, ref: torch.Tensor) -> None:
    scale = ref.float().abs().amax(dim=1, keepdim=True)
    element = ((out.float() - ref.float()).abs() / scale).max().item() / ULP[BF16]
    unequal = (out != ref).float().mean().item()
    print(
        f"\n  {label}: largest difference {element:.2f} bf16 ulp, {unequal:.2e} of the elements differ"
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    x, weight = _operands(spec["m"], spec["k"], spec["n"], _seed(cell.why))
    out = op(x, weight)
    ref = op.reference(x, weight)
    assert out.shape == (spec["m"], spec["n"]) and out.dtype == BF16
    _report(cell.why[:40], out, ref)
    assert_within_ulp(out, ref, element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP)


def test_agrees_with_the_cublas_entry() -> None:
    """A ModelCore runs either entry on the same operands, by the step's size."""
    x, weight = _operands(9, 8192, 2560, 17)
    ours = op(x, weight)
    theirs = cublas_mm(x, weight)
    _report("against cublas_mm", ours, theirs)
    assert_within_ulp(ours, theirs, element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP)


def test_runs_inside_a_cuda_graph() -> None:
    """The entry is for a captured decode step: a replay must read the operands' current contents."""
    x, weight = _operands(9, 2048, 8192, 19)
    op(x, weight)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(x, weight)
    fresh, _ = _operands(9, 2048, 8192, 23)
    x.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize()
    assert_within_ulp(out, op.reference(x, weight), element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP)


@pytest.mark.parametrize("case", ["row_major_weight", "fp32_x"])
def test_guard(case) -> None:
    x, weight = _operands(3, 64, 32, 3)
    op.is_valid(x, weight)
    if case == "row_major_weight":
        weight, match = weight.contiguous(), "column-major"
    else:
        x, match = x.float(), "bf16"
    with pytest.raises(AssertionError, match=match):
        op.is_valid(x, weight)
