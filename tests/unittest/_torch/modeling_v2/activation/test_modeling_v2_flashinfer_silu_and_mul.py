# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the flashinfer_silu_and_mul catalog entry.

The entry owns what is certified. This file turns a cell's spec into tensors
and drives the inputs the guard exists to refuse.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (
    flashinfer_silu_and_mul as op,
)

__extra_import_path__ = [".."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import (  # noqa: E402,F401 — path above; certifying is a pytest fixture
    certifying,
    validating,
)

assert torch.cuda.is_available(), "flashinfer_silu_and_mul requires a CUDA device"


def _build(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(spec["shape"], generator=g, device="cuda").to(spec["dtype"])


# The shapes each shipped target calls this entry with, by target directory
# under `models/`. The entry's own `CELLS` are the op's whoever calls it.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "deepseek_v3/r1_0528_nvfp4__sm_10x__default": (
        Cell(
            why="deepseek default at attention TP8: the shared expert's gate+up, 2 x 2048/8",
            spec=dict(shape=(16, 512), dtype=torch.bfloat16),
        ),
    ),
    "mistral_large4/mistral_large_4_nvfp4__sm_103__tep": (
        Cell(
            why="ML4 tep4 dense layer 0 gate+up: 2 x 24576/4",
            spec=dict(shape=(16, 12288), dtype=torch.bfloat16),
        ),
        Cell(
            why="ML4 tep4 shared expert gate+up: 2 x 6144/4",
            spec=dict(shape=(16, 3072), dtype=torch.bfloat16),
        ),
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:40] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    x = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    out = op(x)
    assert out.shape == (*x.shape[:-1], x.shape[-1] // 2)
    assert out.data_ptr() != x.data_ptr(), "the op must return a new tensor"
    torch.testing.assert_close(out, op.reference(x))


@pytest.mark.parametrize(
    ("width", "max_rows", "probes"),
    [
        (27648, 8192, (1, 6, 64, 384, 512, 8191)),
        (13824, 8192, (1, 64, 384, 5120)),
        (6912, 8192, (1, 6, 64, 384, 512, 8191)),
        (3456, 8192, (1, 64, 384, 8191)),
        (768, 8192, (1, 64, 384, 8191)),
        (384, 8192, (1, 64, 384, 8191)),
        (4608, 384, (1, 6, 64, 383)),
    ],
)
def test_batch_invariance_across_split_and_single_cta(width, max_rows, probes) -> None:
    """Leading rows stay bitwise equal across split-CTA (< 2*SMs, width > 4096) and single-CTA."""
    g = torch.Generator(device="cuda").manual_seed(1234 + width)
    x_full = torch.randn((max_rows, width), generator=g, device="cuda").to(torch.bfloat16)
    with validating(op):
        out_full = op(x_full)
        for rows in probes:
            assert torch.equal(op(x_full[:rows]), out_full[:rows])


@pytest.mark.parametrize(
    ("rows", "width"),
    [
        (1, 6912),
        (6, 6912),
        (64, 27648),
        (384, 6912),
        (64, 768),
        (6, 4608),
        (384, 4608),
    ],
)
def test_cuda_graph_capture_replay(rows, width) -> None:
    """Captured replay on fresh inputs is bitwise equal to eager for both kernel paths."""
    g = torch.Generator(device="cuda").manual_seed(777 + rows * 100 + width)
    x = torch.randn((rows, width), generator=g, device="cuda").to(torch.bfloat16)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        op(x)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out_graph = op(x)

    x_new = torch.randn((rows, width), generator=g, device="cuda").to(torch.bfloat16)
    x.copy_(x_new)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, op(x_new))


def test_op_rejects_empty_rows_and_fp32() -> None:
    """Zero rows and fp32 raise inside the op itself, so `is_valid` does not duplicate them."""
    with pytest.raises(RuntimeError, match="Failed to launch kernel"):
        op(torch.empty(0, 6912, dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(RuntimeError, match="failed to dispatch data type"):
        op(torch.randn(4, 6912, dtype=torch.float32, device="cuda"))


@pytest.mark.parametrize(
    "width,match",
    [
        (4095, "must be even"),
        # 24 bf16 elements is 48 bytes per row, which the op's own row check
        # accepts; the half is 24 bytes, so the second half starts mid-vector.
        (24, "16-byte vectors"),
        # The only width that reaches the third assert: for the half to be a
        # whole number of 16-byte vectors *and* smaller than one, it has to be
        # zero. Worth a case anyway -- it is the difference between a guard
        # that is unreachable and one that is merely narrow.
        (0, "at least one 16-byte vector"),
    ],
)
def test_guard_refuses_widths_the_kernel_faults_on(width, match) -> None:
    """A misaligned half kills the CUDA context rather than raising.

    That is why these are `is_valid` and not left to the op: the failure is
    unrecoverable and its message names neither the op nor the shape.
    """
    x = torch.randn(4, width, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match=match):
        with validating(op):
            op(x)


def test_guard_refuses_strided_and_misaligned_inputs() -> None:
    """The kernel ignores strides and faults on bases off a 16-byte boundary."""
    strided = torch.randn(8, 3072, dtype=torch.bfloat16, device="cuda")[::2]
    with pytest.raises(AssertionError, match="contiguous"):
        with validating(op):
            op(strided)

    misaligned = torch.randn(4, 3074, dtype=torch.bfloat16, device="cuda")[:, 1:-1]
    with pytest.raises(AssertionError, match="contiguous|16-byte aligned"):
        with validating(op):
            op(misaligned)
