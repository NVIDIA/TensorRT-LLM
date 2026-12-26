# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the rms_norm_gated_token_major catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.norm.rms_norm_gated_token_major import (
    rms_norm_gated_token_major as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "rms_norm_gated_token_major requires a CUDA device"


def _build(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    t, heads, n, dt = spec["tokens"], spec["heads"], spec["width"], spec["dtype"]
    x = torch.randn(t * heads, n, generator=g, device="cuda").to(dt)
    extra = spec["z_extra"]
    if extra:
        proj = torch.randn(t, heads * n + extra, generator=g, device="cuda").to(dt)
        z = proj[:, extra:].view(t, heads, n)
    else:
        z = torch.randn(t, heads, n, generator=g, device="cuda").to(dt)
    weight = torch.randn(n, generator=g, device="cuda").to(dt)
    fp8_scale = (
        torch.tensor([spec["fp8_scale"]], dtype=torch.float32, device="cuda")
        if spec["fp8_scale"] is not None
        else None
    )
    return x, z, weight, spec["eps"], fp8_scale, spec["gate_activation"]


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    x, z, weight, _, fp8_scale, _ = args
    before = [x.clone(), z.clone(), weight.clone()]

    out = op(*args)
    ref = op.reference(*args)

    assert out.shape == x.shape and out.is_contiguous()
    for cur, prev in zip((x, z, weight), before):
        assert torch.equal(cur, prev)
    if fp8_scale is not None:
        assert out.dtype == torch.float8_e4m3fn
        torch.testing.assert_close(out.float(), ref.float(), rtol=0.125, atol=1e-2)
    else:
        assert out.dtype == x.dtype
        torch.testing.assert_close(out, ref)


def test_guards_refuse_wrong_weight_length_and_bad_scale() -> None:
    x, z, weight, eps, _, act = _build(op.CELLS[0].spec, seed=12)
    long_weight = torch.cat([weight, torch.randn(64, dtype=weight.dtype, device="cuda")])
    with pytest.raises(AssertionError, match="weight must be 1-D of length"):
        with validating(op):
            op(x, z, long_weight, eps, None, act)

    bad_scale = torch.ones(2, dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="fp8_scale must have 1 element"):
        with validating(op):
            op(x, z, weight, eps, bad_scale, act)
