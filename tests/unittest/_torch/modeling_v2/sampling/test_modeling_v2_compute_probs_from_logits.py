# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the compute_probs_from_logits catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.sampling.compute_probs_from_logits import (
    compute_probs_from_logits as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or not IS_FLASHINFER_AVAILABLE:
    pytest.skip("compute_probs_from_logits requires CUDA and FlashInfer", allow_module_level=True)


def _build(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows, vocab = spec["rows"], spec["vocab"]
    logits = torch.randn(rows, vocab, generator=g, device="cuda", dtype=torch.float32) * 2.0
    temperatures = torch.full((rows,), spec["temperature"], dtype=torch.float32, device="cuda")
    enabled = (
        torch.rand(rows, generator=g, device="cuda") < 0.5
        if spec["mixed"]
        else torch.ones(rows, dtype=torch.bool, device="cuda")
    )
    top_k = None
    if spec["top_k"] is not None:
        on = torch.full((rows,), spec["top_k"], dtype=torch.int32, device="cuda")
        off = torch.full((rows,), torch.iinfo(torch.int32).max, dtype=torch.int32, device="cuda")
        top_k = torch.where(enabled, on, off)
        if spec["mixed"]:
            top_k[0] = 0
    top_p = None
    if spec["top_p"] is not None:
        on = torch.full((rows,), spec["top_p"], dtype=torch.float32, device="cuda")
        off = torch.ones((rows,), dtype=torch.float32, device="cuda")
        top_p = torch.where(enabled, on, off)
    return logits, temperatures, top_k, top_p


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    probs = op(*args)
    ref = op.reference(*args)
    assert probs.shape == ref.shape and probs.dtype == torch.float32
    torch.testing.assert_close(
        probs.sum(dim=-1), torch.ones(probs.shape[0], device="cuda"), atol=1e-4, rtol=1e-4
    )
    row_l1 = (probs - ref).abs().sum(dim=-1)
    assert row_l1.max().item() <= 5e-4, f"max row L1 {row_l1.max().item():.3e}"


def test_guards_refuse_bad_temps_and_top_p() -> None:
    logits, temps, top_k, top_p = _build(op.CELLS[0].spec, seed=3)
    bad_t = temps.clone()
    bad_t[0] = 0.0
    with pytest.raises(AssertionError, match="strictly positive"):
        with validating(op):
            op(logits, bad_t, top_k, top_p)

    bad_p = top_p.clone()
    bad_p[0] = 0.0
    with pytest.raises(AssertionError, match="top_p must be strictly positive"):
        with validating(op):
            op(logits, temps, top_k, bad_p)
