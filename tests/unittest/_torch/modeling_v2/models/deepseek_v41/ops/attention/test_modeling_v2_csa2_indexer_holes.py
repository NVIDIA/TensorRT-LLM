# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rows' hole flags of an index owner's decode descriptors (`csa2_indexer_holes`) against its reference."""

import pytest
import torch

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_holes import (  # noqa: E402
    csa2_indexer_holes,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 (the full-logits hole flags)",
)
DEV, PAGE = "cuda", 64


def _holes_inputs(spec):
    """One request's decode rows, row j seeing `first + j` keys over `pages` validity bytes."""
    rows, cap, first = spec["rows"], spec["pages"], spec["first"]
    visible = torch.arange(first, first + rows, dtype=torch.int32, device=DEV)
    valid = torch.ones(rows, cap, dtype=torch.bool, device=DEV)
    for kind in spec["unmapped"]:
        if kind == "boundary":
            valid[:, -(-first // PAGE)] = False
        elif kind == "past":
            valid[:, -(-(first + rows - 1) // PAGE) :] = False
        else:
            valid[:, -1] = False
    if "zero_page_row" in spec:
        valid[spec["zero_page_row"], 0] = False
    if "empty_row" in spec:
        visible[spec["empty_row"]] = 0
    return valid, visible


@pytest.mark.parametrize("cell", csa2_indexer_holes.CELLS, ids=lambda c: c.why[:48])
@torch.inference_mode()
def test_indexer_holes_cells(cell, certifying):  # noqa: F811
    """The rows' hole flags bit for bit the reference's (16-byte and byte loads, a hole only some rows see)."""
    certifying(csa2_indexer_holes)
    valid, visible = _holes_inputs(cell.spec)
    # built at load, as the target's `post_load` does once the device holds tensors
    csa2_indexer_holes.prepare(valid.device)
    got = csa2_indexer_holes(valid, visible)
    want = csa2_indexer_holes.reference(valid, visible)
    assert got.dtype == torch.int32 and torch.equal(got, want)
    if "boundary" in cell.spec["unmapped"]:
        assert 0 < int(want.sum()) < want.numel(), "the cell's hole is seen by some rows only"
