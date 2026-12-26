# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the mla_rope_inplace catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.attention.mla_rope_inplace import (
    mla_rope_inplace as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "mla_rope_inplace requires a CUDA device"


def _cos_sin_cache(max_pos: int, rope_dim: int, base: float = 10000.0) -> torch.Tensor:
    half = rope_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32, device="cuda") / half))
    pos = torch.arange(max_pos, dtype=torch.float32, device="cuda").unsqueeze(1)
    angles = pos * inv_freq.unsqueeze(0)
    return torch.stack([angles.cos(), angles.sin()], dim=1).contiguous()


def _build(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n, heads, nope_dim, rope_dim = spec["n"], spec["heads"], spec["nope_dim"], spec["rope_dim"]
    data = torch.randn(n, heads, nope_dim + rope_dim, generator=g, device="cuda").to(spec["dtype"])
    pos = torch.randint(0, 512, (n,), generator=g, device="cuda", dtype=torch.int32)
    cache = _cos_sin_cache(512, rope_dim)
    return data, pos, cache, heads, nope_dim, rope_dim, spec["inverse"], spec["is_neox"]


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    data, pos, cache, heads, nope_dim, rope_dim, inverse, is_neox = args
    before = data.clone()
    ref = op.reference(*args)
    out = op(*args)
    assert out is data
    if nope_dim > 0:
        assert torch.equal(out[..., :nope_dim], before[..., :nope_dim])
    torch.testing.assert_close(out, ref)


def test_forward_then_inverse_recovers_input() -> None:
    args = list(_build(op.CELLS[0].spec, seed=3))
    orig = args[0].clone()
    op(*args)
    inv_args = list(args)
    inv_args[6] = True
    op(*inv_args)
    torch.testing.assert_close(args[0], orig, rtol=2e-2, atol=2e-2)


def test_guards_refuse_oob_positions_and_bad_alignment() -> None:
    args = list(_build(op.CELLS[0].spec, seed=5))
    bad_pos = list(args)
    bad_pos[1] = bad_pos[1].clone()
    bad_pos[1][0] = 512
    with pytest.raises(AssertionError, match="outside"):
        with validating(op):
            op(*bad_pos)

    bad_nope = list(args)
    bad_nope[4] = args[4] - 2
    bad_nope[5] = args[5] + 2
    with pytest.raises(AssertionError, match="multiple of 16 bytes"):
        with validating(op):
            op(*bad_nope)
