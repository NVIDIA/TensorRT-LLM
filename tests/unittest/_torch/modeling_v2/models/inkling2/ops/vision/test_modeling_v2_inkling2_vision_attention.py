# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the inkling2_vision_attention entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.inkling2.ops.vision.inkling2_vision_attention import (
    inkling2_vision_attention as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "inkling2_vision_attention requires a CUDA device"

HEADS, HEAD_DIM = 16, 64


def _build(segments, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = sum(segments)
    q, k, v = (
        torch.randn(rows, HEADS, HEAD_DIM, generator=g, device="cuda").to(torch.bfloat16)
        for _ in range(3)
    )
    return q, k, v, list(segments)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _build(cell.spec["segments"], zlib.crc32(cell.why.encode()) % 2**31)
    out, ref = op(*args), op.reference(*args)
    assert out.shape == (sum(cell.spec["segments"]), HEADS * HEAD_DIM)
    # SDPA rounds its probabilities to bf16 for the second product; fp32 throughout in the
    # reference.
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=1.0)


def test_no_attention_across_images():
    q, k, v, segments = _build((7, 9), 1)
    out = op(q, k, v, segments)
    k2, v2 = k.clone(), v.clone()
    k2[7:], v2[7:] = -k2[7:], 3 * v2[7:]
    torch.testing.assert_close(op(q, k2, v2, segments)[:7], out[:7], atol=0, rtol=0)
    assert not torch.equal(op(q, k2, v2, segments)[7:], out[7:])


def test_one_segment_attends_to_all_of_its_rows():
    """No causal mask: the first row's output depends on the last row's value."""
    q, k, v, segments = _build((6,), 2)
    out = op(q, k, v, segments)
    v2 = v.clone()
    v2[-1] = v2[-1] + 4
    assert not torch.equal(op(q, k, v2, segments)[0], out[0])


def test_guard_refuses_segments_that_miss_rows():
    q, k, v, _ = _build((5,), 3)
    with pytest.raises(AssertionError, match="cover"):
        with validating(op):
            op(q, k, v, [4])
