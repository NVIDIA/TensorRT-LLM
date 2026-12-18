# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the inkling2_vision_rope entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.inkling2.ops.vision.inkling2_vision_embed import (
    patch_positions,
)
from tensorrt_llm._torch.modeling_v2.models.inkling2.ops.vision.inkling2_vision_rope import (
    inkling2_vision_rope as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "inkling2_vision_rope requires a CUDA device"

THETA, MERGE = 10000.0, 2


def _build(grids, heads, head_dim, seed):
    """A sequence as the tower makes it: a class token at (0, 0), then the patches at
    (row + 1, column + 1)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    parts = []
    for grid in grids:
        parts += [torch.zeros(1, 2, dtype=torch.int64), patch_positions([grid], MERGE) + 1]
    positions = torch.cat(parts).cuda()
    rows = positions.shape[0]
    q = torch.randn(rows, heads, head_dim, generator=g, device="cuda").to(torch.bfloat16)
    k = torch.randn(rows, heads, head_dim, generator=g, device="cuda").to(torch.bfloat16)
    return q, k, positions, THETA


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    args = _build(spec["grids"], spec["heads"], spec["head_dim"], zlib.crc32(cell.why.encode()))
    out, ref = op(*args), op.reference(*args)
    for got, want in zip(out, ref):
        # fp32 against fp64, each rounded once to bf16: where an exact value lies at a rounding
        # boundary the two round apart by one bf16 spacing (2 units here), which the 1080p cell's
        # 5.3M elements reach once.
        assert_within_ulp(got, want, element_ulp=2.0, rms_ulp=0.1)


def test_the_class_token_is_not_rotated():
    q, k, positions, theta = _build(((2, 2),), 4, 64, 1)
    rq, rk = op(q, k, positions, theta)
    assert torch.equal(rq[0], q[0]) and torch.equal(rk[0], k[0])


def test_columns_rotate_the_first_half_of_the_pairs_and_rows_the_second():
    """A patch in row 1 at column 5 against one in row 5 at column 1: swapping the halves would
    make them alike."""
    q = torch.ones(2, 1, 64, dtype=torch.bfloat16, device="cuda")
    positions = torch.tensor([[1, 5], [5, 1]], device="cuda")
    rq, _ = op(q, q, positions, THETA)
    angle = torch.tensor(5.0)  # column 5 at the first, highest frequency (f_0 = 1)
    first_pair = torch.stack([angle.cos() - angle.sin(), angle.cos() + angle.sin()])
    torch.testing.assert_close(rq[0, 0, :2].float(), first_pair.cuda(), atol=1e-2, rtol=0)
    assert not torch.allclose(rq[0].float(), rq[1].float(), atol=1e-2)


def test_guard_refuses_float_positions():
    q, k, positions, theta = _build(((1, 1),), 2, 64, 2)
    with pytest.raises(AssertionError, match="integer"):
        with validating(op):
            op(q, k, positions.float(), theta)
