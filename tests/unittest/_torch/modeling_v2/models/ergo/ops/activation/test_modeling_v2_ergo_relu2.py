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
pytestmark = pytest.mark.skipif(
    torch.cuda.get_device_capability() != (10, 3),
    reason="certified on sm_103",
)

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


@pytest.mark.parametrize("width", [512, 2048])
def test_dependent_activation_graph_replay(width: int) -> None:
    """Each activation must see the previous grid's stores on every replay."""
    x = _rows(9, width, 17) * 0.125
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        scratch = x.clone()
        op(scratch, enable_pdl=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            scratch.copy_(x)
            op(scratch, enable_pdl=True)
            op(scratch, enable_pdl=True)
        for _ in range(3):
            x.neg_()
            graph.replay()
            assert torch.equal(scratch, op.reference(op.reference(x)))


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


def test_guard_refuses_strided_or_overlapping_rows() -> None:
    x = _rows(3, 64, 3)
    op.is_valid(x)
    # A column slice has a row stride wider than its width: its rows stay apart.
    op.is_valid(x[:, :32])
    with pytest.raises(AssertionError, match="dense rows"):
        op.is_valid(x[:, ::2])
    # One row expanded to two: both programs would write the same addresses.
    with pytest.raises(AssertionError, match="overlap"):
        op.is_valid(x[:1].expand(2, -1))
