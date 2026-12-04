# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the ergo_relu2 entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.activation.ergo_relu2 import ergo_relu2 as op

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "ergo_relu2 requires a CUDA device"

BF16 = torch.bfloat16


def _seed(text: str) -> int:
    return zlib.crc32(text.encode()) % 2**31


def _rows(tokens: int, width: int, seed: int) -> torch.Tensor:
    """bf16 `[T, W]` on both sides of zero, with rows of very different scales."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, width, generator=g, device="cuda")
    return (x * torch.exp(2.0 * torch.randn(tokens, 1, generator=g, device="cuda"))).to(BF16)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    x = _rows(cell.spec["tokens"], cell.spec["width"], _seed(cell.why))
    ref = op.reference(x)
    out = op(x)
    assert out is x, "the entry works in place and returns its argument"
    # One fp32 square and one rounding on each side: the same bits.
    assert torch.equal(out, ref)


def test_square_is_taken_in_fp32() -> None:
    """Squaring in bf16 rounds twice. On a value whose square needs more than bf16's 8 bits
    the two differ, and the entry gives the once-rounded one."""
    x = torch.tensor([[1.2421875, -3.0, 0.0, 255.0]], dtype=BF16, device="cuda")
    out = op(x.clone())
    want = torch.tensor([[1.2421875**2, 0.0, 0.0, 255.0**2]], device="cuda").to(BF16)
    assert torch.equal(out, want)
    assert out[0, 1] == 0 and out[0, 2] == 0, "a negative input gives zero"


def test_special_values_follow_torch() -> None:
    x = torch.tensor([[float("nan"), float("inf"), -float("inf"), -0.0]], dtype=BF16, device="cuda")
    out = op(x.clone())
    assert torch.isnan(out[0, 0]), "a NaN is propagated, as torch.relu does"
    assert torch.isinf(out[0, 1]) and out[0, 1] > 0
    assert out[0, 2] == 0 and out[0, 3] == 0


def test_a_row_stride_wider_than_the_width_is_honoured() -> None:
    """A column slice has dense rows with a stride wider than its width; the rest is not written."""
    wide = _rows(7, 512, 5)
    before = wide.clone()
    view = wide[:, :384]
    op(view)
    assert torch.equal(view, op.reference(before[:, :384]))
    assert torch.equal(wide[:, 384:], before[:, 384:])


def test_runs_inside_a_cuda_graph() -> None:
    x = _rows(9, 2048, 7)
    op(x.clone())  # compile outside the capture
    work = x.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(work)
    fresh = _rows(9, 2048, 8)
    work.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(work, op.reference(fresh))


def test_guard_refuses_strided_rows() -> None:
    x = _rows(3, 64, 3)
    op.is_valid(x)
    with pytest.raises(AssertionError, match="dense rows"):
        op.is_valid(x[:, ::2])
