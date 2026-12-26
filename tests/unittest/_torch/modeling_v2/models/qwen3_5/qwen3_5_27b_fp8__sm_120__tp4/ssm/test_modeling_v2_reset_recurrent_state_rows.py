# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the reset_recurrent_state_rows entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.reset_recurrent_state_rows import (  # noqa: E501
    COALESCED_LAYERS,
    REC_SHAPE,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.reset_recurrent_state_rows import (  # noqa: E501
    reset_recurrent_state_rows as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../..", "../.."]
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

pytestmark = pytest.mark.skipif(
    get_sm_version() != 120,
    reason="the Qwen3.5/3.6-27B FP8 sm_120 tp4 entries are certified on sm_120",
)

DEV = "cuda"


def _build(spec, seed):
    """`__call__`'s arguments, plus the backing allocation a layer view views."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    slots = spec["slots"]
    backing = None
    if spec["layout"] == "coalesced":
        # The cache manager v2's view: every GDN layer's state of a slot in one page.
        backing = torch.randn(slots, COALESCED_LAYERS, *REC_SHAPE, generator=g, device=DEV)
        rec = backing[:, 0]
    else:
        rec = torch.randn(slots, *REC_SHAPE, generator=g, device=DEV)
    indices = torch.tensor(spec["indices"], dtype=torch.int32, device=DEV)
    flags = torch.tensor(spec["flags"], dtype=torch.bool, device=DEV)
    return [rec, indices, flags], backing


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    certifying(op)
    spec = cell.spec
    args, backing = _build(spec, seed=zlib.crc32(cell.why.encode()))
    rec, indices, flags = args
    before = None if backing is None else backing.clone()
    indices_before, flags_before = indices.clone(), flags.clone()
    want = op.reference(*args)

    got = op(*args)

    assert got is rec, "returns the pool it was handed"
    assert torch.equal(got, want), "pool differs from the reference"
    assert torch.equal(indices, indices_before) and torch.equal(flags, flags_before)
    # A reset row is +0.0 by bit pattern, and a row a request keeps is bitwise as it was.
    reset = [s for s, f in zip(indices.tolist(), flags.tolist()) if not f]
    assert reset, "the cell resets at least one row"
    for s in reset:
        assert (got[s].contiguous().view(torch.int32) == 0).all(), s
    if backing is not None:
        # The other layers' states between this layer's rows stay bitwise.
        assert torch.equal(backing[:, 1:], before[:, 1:])


def test_guard_refuses_index_tensors_the_op_misreads() -> None:
    """A stride-2 `state_indices` view is read through its base pointer as a flat buffer, so the guard
    refuses it."""
    rec = torch.randn(6, *REC_SHAPE, device=DEV)
    indices = torch.tensor([0, 9, 1, 9, 2, 9], dtype=torch.int32, device=DEV)[::2]
    flags = torch.zeros(3, dtype=torch.bool, device=DEV)
    with pytest.raises(AssertionError, match="state_indices must be a contiguous 1-D tensor"):
        with validating(op):
            op(rec, indices, flags)
