# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the sample_from_logits_op catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.sampling.sample_from_logits_op import (
    sample_from_logits_op as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or not IS_FLASHINFER_AVAILABLE:
    pytest.skip("sample_from_logits_op requires CUDA and FlashInfer", allow_module_level=True)


def _build(spec: dict, seed_val: int):
    g = torch.Generator(device="cuda").manual_seed(seed_val)
    rows, vocab = spec["rows"], spec["vocab"]
    logits = torch.randn(rows, vocab, generator=g, device="cuda", dtype=torch.float32) * 2.0
    temperatures = torch.full((rows,), spec["temperature"], dtype=torch.float32, device="cuda")
    if spec["greedy_rows"]:
        temperatures[: spec["greedy_rows"]] = 1e-5
    top_k = (
        torch.full((rows,), spec["top_k"], dtype=torch.int32, device="cuda")
        if spec["top_k"] is not None
        else None
    )
    top_p = (
        torch.full((rows,), spec["top_p"], dtype=torch.float32, device="cuda")
        if spec["top_p"] is not None
        else None
    )
    seed = torch.arange(100, 100 + rows, dtype=torch.int64, device="cuda")
    offset = torch.zeros(rows, dtype=torch.int64, device="cuda")
    return logits, temperatures, top_k, top_p, seed, offset


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    args = _build(s, seed_val=zlib.crc32(cell.why.encode()) % 2**31)
    logits, temperatures, top_k, top_p, seed, offset = args
    probs = op.reference(*args)
    tokens_1 = op(*args)
    tokens_2 = op(*args)

    assert tokens_1.shape == (s["rows"],) and tokens_1.dtype == torch.int32
    assert torch.equal(tokens_1, tokens_2), "same (seed, offset) must reproduce identically"
    assert bool(((tokens_1 >= 0) & (tokens_1 < s["vocab"])).all())

    # Greedy-sentinel rows select argmax; filtered rows lie inside distribution support.
    if s["greedy_rows"]:
        assert torch.equal(
            tokens_1[: s["greedy_rows"]], logits[: s["greedy_rows"]].argmax(dim=-1).int()
        )
    if s["top_k"] is not None and s["top_p"] is None:
        sampled_p = probs.gather(1, tokens_1.long().unsqueeze(-1)).squeeze(-1)
        assert bool((sampled_p > 0).all())


def test_empirical_distribution_matches_reference() -> None:
    rows, vocab = 16384, 64
    g = torch.Generator(device="cuda").manual_seed(17)
    row_logits = torch.randn(1, vocab, generator=g, device="cuda") * 1.5
    logits = row_logits.expand(rows, vocab).contiguous()
    temps = torch.full((rows,), 0.9, dtype=torch.float32, device="cuda")
    top_k = torch.full((rows,), 16, dtype=torch.int32, device="cuda")
    seed = torch.arange(rows, dtype=torch.int64, device="cuda")
    offset = torch.zeros(rows, dtype=torch.int64, device="cuda")

    tokens = op(logits, temps, top_k, None, seed, offset)
    ref_probs = op.reference(logits[:1], temps[:1], top_k[:1], None)[0]
    counts = torch.bincount(tokens.long(), minlength=vocab).float()
    tv = 0.5 * (counts / rows - ref_probs).abs().sum().item()
    assert tv < 0.03, f"empirical total-variation distance {tv:.4f}"


def test_guard_refuses_non_positive_temperature() -> None:
    args = list(_build(op.CELLS[0].spec, seed_val=9))
    bad_t = args[1].clone()
    bad_t[0] = -1.0
    args[1] = bad_t
    with pytest.raises(AssertionError, match="strictly positive"):
        with validating(op):
            op(*args)
