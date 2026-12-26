# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the causal_conv1d_update catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.attention.causal_conv1d_update import (
    causal_conv1d_update as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "causal_conv1d_update requires a CUDA device"

_POOL_SLOTS = 160
_PAD_SLOT_ID = -1


def _build(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    batch, dim, stride = spec["batch"], spec["dim"], spec["x_stride"]
    seqlen = spec["seqlen"]
    if seqlen is None:
        proj = torch.randn(batch, stride, generator=g, device="cuda").to(torch.bfloat16)
        x = proj[:, :dim]
    else:
        proj = torch.randn(batch, dim, seqlen, generator=g, device="cuda").to(torch.bfloat16)
        x = proj
    backing = torch.randn(_POOL_SLOTS, 4, dim, spec["width"] - 1, generator=g, device="cuda").to(
        torch.bfloat16
    )
    conv_state = backing[:, 0]
    weight = (torch.randn(dim, spec["width"], generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    bias = torch.randn(dim, generator=g, device="cuda").to(torch.bfloat16) if spec["bias"] else None
    if spec["scattered"]:
        slots = torch.randperm(_POOL_SLOTS, generator=g, device="cuda")[:batch].tolist()
    else:
        slots = list(range(batch))
    if spec["pad"]:
        slots[1] = _PAD_SLOT_ID
    indices = torch.tensor(slots, dtype=torch.int32, device="cuda")
    args = [x, conv_state, weight, bias, spec["silu"], None, indices, _PAD_SLOT_ID]
    return args, proj, backing, slots


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args, proj, backing, slots = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    x, conv_state, weight = args[:3]
    proj_before, backing_before = proj.clone(), backing.clone()
    x_before = x.clone()
    ref_x, ref_state = op.reference(*args)

    returned = op(*args)

    assert returned is x
    torch.testing.assert_close(x, ref_x)
    assert torch.equal(conv_state, ref_state)
    assert torch.equal(backing[:, 1:], backing_before[:, 1:])
    if cell.spec["seqlen"] is None and cell.spec["x_stride"] > cell.spec["dim"]:
        assert torch.equal(proj[:, cell.spec["dim"] :], proj_before[:, cell.spec["dim"] :])
    for row, slot in enumerate(slots):
        if slot == _PAD_SLOT_ID:
            assert torch.equal(x[row], x_before[row])


def test_guards_refuse_shared_and_oob_slots() -> None:
    args, _, _, _ = _build(op.CELLS[0].spec, seed=21)
    args[6] = torch.tensor([3, 7, 3] + list(range(10, 23)), dtype=torch.int32, device="cuda")
    with pytest.raises(AssertionError, match="two rows naming one slot"):
        with validating(op):
            op(*args)

    args[6] = torch.tensor([_POOL_SLOTS] + list(range(1, 16)), dtype=torch.int32, device="cuda")
    with pytest.raises(AssertionError, match="illegal memory access"):
        with validating(op):
            op(*args)
