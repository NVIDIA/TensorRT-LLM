# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the renorm_moe_routing_op catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.moe.renorm_moe_routing_op import (
    renorm_moe_routing_op as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "renorm_moe_routing_op requires a CUDA device"


def _logits(spec: dict, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    if spec["dist"] == "coarse":
        x = torch.randint(
            0, 3, (spec["tokens"], spec["num_experts"]), device="cuda", generator=g
        ).float()
    else:
        x = torch.randn(spec["tokens"], spec["num_experts"], device="cuda", generator=g)
    return x.to(spec["logits_dtype"])


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    logits = _logits(s, seed=zlib.crc32(cell.why.encode()) % 2**31)
    ids, weights = op(logits, s["topk"], s["output_dtype"])
    ref_ids, ref_weights = op.reference(logits, s["topk"], s["output_dtype"])

    assert ids.dtype == torch.int32 and ids.is_contiguous()
    assert weights.dtype == (s["output_dtype"] or torch.float32) and weights.is_contiguous()
    assert torch.equal(ids, ref_ids)
    assert torch.equal(weights, ref_weights), "weights are expected bit-exact against reference"


def test_distinct_from_default_moe_routing_op() -> None:
    logits = torch.randn(16, 128, dtype=torch.float32, device="cuda")
    _, renorm_w = op(logits, 4, torch.float32)
    _, default_w = torch.ops.trtllm.default_moe_routing_op(logits, 4, torch.float32)
    torch.testing.assert_close(renorm_w.sum(dim=-1), torch.ones(16, device="cuda"))
    assert float(default_w.sum(dim=-1).max()) < 0.9


def test_guards_refuse_strided_and_excess_topk() -> None:
    logits = torch.randn(4, 16, dtype=torch.float32, device="cuda")[:, ::2]
    with pytest.raises(AssertionError, match="must be contiguous"):
        with validating(op):
            op(logits, 4, torch.bfloat16)

    dense = torch.randn(4, 4, dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="exceeds num_experts"):
        with validating(op):
            op(dense, 5, torch.bfloat16)
