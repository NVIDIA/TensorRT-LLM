# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the strict_accept catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.speculative.strict_accept import strict_accept as op

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "strict_accept requires CUDA"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    nc, ng, k = s["num_contexts"], s["num_gens"], s["draft_len"]
    batch = nc + ng
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    target = torch.randint(
        0, 1000, (nc + ng * (k + 1),), generator=g, device="cuda", dtype=torch.int32
    )
    width = s.get("draft_width", k)
    draft_buf = torch.randint(
        0, 1000, (max(ng, 1), width), generator=g, device="cuda", dtype=torch.int32
    )
    draft = draft_buf[:ng, :k]
    if ng > 0:
        tgt_g = target[nc:].view(ng, k + 1)
        for b in range(ng):
            m = b % (k + 1)
            draft[b, :m] = tgt_g[b, :m]
            if m < k:
                draft[b, m] = (tgt_g[b, m] + 1) % 1000

    got_acc, got_num = op(target, draft, nc, batch)
    ref_acc, ref_num = op.reference(target, draft, nc, batch)
    assert torch.equal(got_num, ref_num)
    if nc:
        assert torch.equal(got_acc[:nc, 0], ref_acc[:nc, 0])
    if ng:
        assert torch.equal(got_acc[nc:], ref_acc[nc:])


def test_guards_refuse_short_target_and_bad_counts() -> None:
    tgt = torch.zeros((10,), dtype=torch.int32, device="cuda")
    dft = torch.zeros((4, 4), dtype=torch.int32, device="cuda")
    with pytest.raises(AssertionError, match="needs 20"):
        with validating(op):
            op(tgt, dft, 0, 4)
    with pytest.raises(AssertionError, match="0 <= num_contexts"):
        with validating(op):
            op(tgt, dft, 5, 4)
