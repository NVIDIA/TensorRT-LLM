# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the fused_strict_accept catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.speculative.fused_strict_accept import (
    fused_strict_accept as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "fused_strict_accept requires CUDA"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    nc, ng, k, forced = s["num_contexts"], s["num_gens"], s["draft_len"], s["force"]
    batch = nc + ng
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    target = torch.randint(
        0, 1000, (nc + ng * (k + 1),), generator=g, device="cuda", dtype=torch.int32
    )
    draft = torch.randint(0, 1000, (max(ng, 1), k), generator=g, device="cuda", dtype=torch.int32)[
        :ng
    ]
    if ng > 0:
        tgt_g = target[nc:].view(ng, k + 1)
        for b in range(ng):
            m = b % (k + 1)
            draft[b, :m] = tgt_g[b, :m]
            if m < k:
                draft[b, m] = (tgt_g[b, m] + 1) % 1000
    force_tuple = None
    if forced is not None:
        pool = torch.zeros((4, k), dtype=torch.int32, device="cuda")
        counter = torch.zeros((1,), dtype=torch.int32, device="cuda")
        force_tuple = (forced, forced, 0.0, pool, counter, 0, k, 4)

    got_acc, got_num = op(target, draft, nc, batch, force=force_tuple)
    ref_acc, ref_num = op.reference(target, draft, nc, batch, force=force_tuple)
    assert torch.equal(got_num, ref_num)
    if nc:
        assert torch.equal(got_acc[:nc, 0], ref_acc[:nc, 0])
    if ng and forced is None:
        assert torch.equal(got_acc[nc:], ref_acc[nc:])
    elif ng and forced is not None:
        for b in range(ng):
            n = int(got_num[nc + b].item())
            assert torch.equal(got_acc[nc + b, :n], ref_acc[nc + b, :n])


def test_guards_refuse_excessive_draft_len_and_short_target() -> None:
    tgt = torch.zeros((64,), dtype=torch.int32, device="cuda")
    dft = torch.zeros((1, 40), dtype=torch.int32, device="cuda")
    with pytest.raises(AssertionError, match="MAX_DRAFT_LEN"):
        with validating(op):
            op(tgt, dft, 0, 1)
    with pytest.raises(AssertionError, match="needs 20"):
        with validating(op):
            op(tgt[:10], torch.zeros((4, 4), dtype=torch.int32, device="cuda"), 0, 4)
    pool = torch.zeros((4,), dtype=torch.float32, device="cuda")
    counter = torch.zeros((1,), dtype=torch.int64, device="cuda")
    with pytest.raises(AssertionError, match="stochastic forced acceptance"):
        with validating(op):
            op(
                tgt[:20],
                torch.zeros((4, 4), dtype=torch.int32, device="cuda"),
                0,
                4,
                force=(1, 3, 0.5, pool, counter, 0, 4, 4),
            )
