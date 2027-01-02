# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the causal_conv1d_fwd catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.attention.causal_conv1d_fwd import (
    causal_conv1d_fwd as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "causal_conv1d_fwd requires a CUDA device"

_WIDTH = 4
_NUM_SLOTS = 16
_PAD_SLOT_ID = -1


def _build(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dim, seq_lens = spec["dim"], spec["seq_lens"]
    total = sum(seq_lens)
    x = torch.randn(dim, total, generator=g, device="cuda").to(torch.bfloat16)
    weight = (torch.randn(dim, _WIDTH, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    bias = (
        torch.randn(dim, generator=g, device="cuda").to(torch.bfloat16)
        if spec["use_bias"]
        else None
    )
    storage = torch.randn(_NUM_SLOTS, dim * (_WIDTH - 1) + 40, generator=g, device="cuda").to(
        torch.bfloat16
    )
    states = storage[:, : dim * (_WIDTH - 1)].view(_NUM_SLOTS, dim, _WIDTH - 1)
    starts = [0]
    for length in seq_lens:
        starts.append(starts[-1] + length)
    qsl = torch.tensor(starts, dtype=torch.int32, device="cuda")
    idx = torch.tensor(spec["slots"], dtype=torch.int32, device="cuda")
    init = torch.tensor(spec["has_init"], dtype=torch.bool, device="cuda")
    if spec["channel_last"]:
        x = x.t().contiguous().t()
        out = torch.empty_like(x)
    else:
        out = None
    return [x, weight, bias, states, qsl, idx, init, spec["silu"], _PAD_SLOT_ID, out], storage


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args, storage = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    x = args[0]
    out_buf = args[9]
    x_before = x.clone()
    ref_out, ref_states = op.reference(*args)

    op(*args)

    got_out = x if out_buf is None else out_buf
    if out_buf is not None:
        assert torch.equal(x, x_before)
    torch.testing.assert_close(got_out, ref_out, rtol=2.0**-7, atol=1e-2)
    assert torch.equal(args[3], ref_states)


def test_guards_refuse_silent_hazards() -> None:
    args, _ = _build(op.CELLS[0].spec, seed=9)
    bad_w = list(args)
    bad_w[1] = torch.zeros(args[0].shape[0], 5, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="dispatches no kernel"):
        with validating(op):
            op(*bad_w)

    bad_slot = list(args)
    bad_slot[5] = torch.tensor(
        [_NUM_SLOTS] + list(op.CELLS[0].spec["slots"][1:]), dtype=torch.int32, device="cuda"
    )
    with pytest.raises(AssertionError, match="slots inside conv_states"):
        with validating(op):
            op(*bad_slot)

    bad_qsl = list(args)
    bad_qsl[4] = torch.tensor([0, 3, 2, 4], dtype=torch.int32, device="cuda")
    bad_qsl[5] = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    bad_qsl[6] = torch.tensor([False, False, False], dtype=torch.bool, device="cuda")
    with pytest.raises(AssertionError, match="nondecreasing"):
        with validating(op):
            op(*bad_qsl)
