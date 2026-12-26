# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the ergo_mm entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.gemm.ergo_mm import SMALL_ROWS
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.gemm.ergo_mm import ergo_mm as op

__extra_import_path__ = ["../../../.."]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "ergo_mm requires a CUDA device"
pytestmark = pytest.mark.skipif(
    torch.cuda.get_device_capability() != (10, 3),
    reason="certified on sm_103",
)

BF16 = torch.bfloat16
# The engine's switch, as a ModelCore reads it at load: `TRTLLM_ENABLE_PDL=0` runs every cell
# without programmatic dependent launch.
PDL = get_env_enable_pdl()
# The ModelCore's bound: the largest step its small-batch kernel takes.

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


def _call(x: torch.Tensor, weight: torch.Tensor, captured: bool) -> torch.Tensor:
    """The op's result: of an eager call, or replayed from a CUDA graph that captured the call.

    A captured cell runs as the engine runs a step for a CUDA graph: a warm-up call, where
    the small-batch kernel compiles, then the capture and a replay.
    """
    if not captured:
        return op(x, weight, SMALL_ROWS, False, PDL)
    op(x, weight, SMALL_ROWS, True, PDL)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(x, weight, SMALL_ROWS, True, PDL)
    graph.replay()
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    x, weight = _operands(spec["m"], spec["k"], spec["n"], _seed(cell.why))
    out = _call(x, weight, spec["captured"])
    ref = op.reference(x, weight, SMALL_ROWS, spec["captured"], PDL)
    assert out.shape == (spec["m"], spec["n"]) and out.dtype == BF16
    _report(cell.why[:40], out, ref)
    assert_within_ulp(out, ref, element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP)


@pytest.mark.parametrize("case", ["row_major_weight", "fp32_x"])
def test_guard(case) -> None:
    x, weight = _operands(3, 64, 32, 3)
    op.is_valid(x, weight, SMALL_ROWS, False, PDL)
    if case == "row_major_weight":
        weight, match = weight.contiguous(), "column-major"
    else:
        x, match = x.float(), "bf16"
    with pytest.raises(AssertionError, match=match):
        op.is_valid(x, weight, SMALL_ROWS, False, PDL)
