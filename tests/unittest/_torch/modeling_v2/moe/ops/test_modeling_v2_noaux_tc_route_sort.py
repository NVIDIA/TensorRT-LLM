# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the noaux_tc_route_sort catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_route_sort import (
    noaux_tc_route_sort as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "noaux_tc_route_sort requires a CUDA device"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    logits = (
        torch.randn((s["m"], s["experts"]), dtype=torch.float32, device="cuda", generator=g) * 2
    )
    bias = torch.randn((s["experts"],), dtype=torch.float32, device="cuda", generator=g) * 0.1
    ids, weights, *_sort_outs = op(logits, bias, s["scale"], s["offset"], s["local"])
    ref_ids, ref_weights = op.reference(logits, bias, s["scale"], s["offset"], s["local"])
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_weights, rtol=1e-6, atol=1e-6)


def test_guards_refuse_bad_dtype_and_expert_bounds() -> None:
    logits = torch.randn((4, 256), dtype=torch.float32, device="cuda")
    bias = torch.zeros((256,), dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="float32"):
        with validating(op):
            op(logits.bfloat16(), bias, 1.0, 0, 128)
    with pytest.raises(AssertionError, match="multiple of 128"):
        with validating(op):
            op(
                torch.randn((4, 200), dtype=torch.float32, device="cuda"),
                torch.zeros((200,), dtype=torch.float32, device="cuda"),
                1.0,
                0,
                100,
            )
    with pytest.raises(AssertionError):
        with validating(op):
            op(logits, bias, 1.0, 200, 128)
