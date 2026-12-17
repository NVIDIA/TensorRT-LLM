# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the kda_prefill_conv catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.attention.kda_prefill_conv import (
    kda_prefill_conv as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107):
    pytest.skip("kda_prefill_conv requires SM100/SM103/SM107", allow_module_level=True)


def _build(spec: dict, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    heads, seq_lens, pool = spec["heads"], spec["seq_lens"], spec["pool"]
    channels = 3 * heads * 128
    src_width = spec["src_width"] or channels
    total = sum(seq_lens)
    src = torch.randn(total, src_width, generator=gen, device="cuda").to(torch.bfloat16)
    weight = (torch.randn(channels, 4, generator=gen, device="cuda") * 0.3).to(torch.bfloat16)
    conv_buf = torch.randn(pool, channels * 3 + 128, generator=gen, device="cuda").to(
        torch.bfloat16
    )
    conv_state = conv_buf[:, : channels * 3].view(pool, channels, 3)
    bounds = [0]
    for length in seq_lens:
        bounds.append(bounds[-1] + length)
    starts = torch.tensor(bounds, dtype=torch.int32, device="cuda")
    slots = torch.tensor(spec["slots"], dtype=torch.int32, device="cuda")
    has_init = torch.tensor(spec["has_init"], dtype=torch.bool, device="cuda")
    return [src, weight, conv_state, starts, slots, has_init, max(seq_lens)]


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    want_q, want_k, want_v, want_state = op.reference(*args)
    q, k, v = op(*args)
    for got, want in ((q, want_q), (k, want_k), (v, want_v)):
        torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)
    assert torch.equal(args[2], want_state)


def test_guards_refuse_bad_starts_and_slots() -> None:
    args = _build(op.CELLS[0].spec, seed=3)
    bad_starts = list(args)
    bad_starts[3] = args[3] + 1
    with pytest.raises(AssertionError, match="starts must monotonically"):
        with validating(op):
            op(*bad_starts)

    bad_slots = list(args)
    bad_slots[4] = torch.tensor([0, 0, 1, 2], dtype=torch.int32, device="cuda")
    with pytest.raises(AssertionError, match="slots must be unique"):
        with validating(op):
            op(*bad_slots)
