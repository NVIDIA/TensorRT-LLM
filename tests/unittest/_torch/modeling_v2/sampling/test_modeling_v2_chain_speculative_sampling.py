# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the chain_speculative_sampling catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.sampling.chain_speculative_sampling import (
    chain_speculative_sampling as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "chain_speculative_sampling requires a CUDA device"


def _probs(rows: int, vocab: int, *, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.softmax(torch.randn(rows, vocab, device="cuda", generator=g) * 1.5, dim=-1)


def _build(spec: dict, seed_val: int):
    batch, num_draft, vocab = spec["batch"], spec["num_draft"], spec["vocab"]
    target_probs_1 = _probs(num_draft + 1, vocab, seed=seed_val)
    if spec["mode"] == "exact_match":
        draft_probs_1 = target_probs_1[:num_draft].clone()
    else:
        draft_probs_1 = _probs(num_draft, vocab, seed=seed_val + 1)
    g = torch.Generator(device="cuda").manual_seed(seed_val + 2)
    draft_tokens_1 = torch.multinomial(draft_probs_1, 1, generator=g).squeeze(-1).int()
    draft_probs = draft_probs_1.unsqueeze(0).expand(batch, -1, -1).contiguous()
    target_probs = target_probs_1.unsqueeze(0).expand(batch, -1, -1).contiguous()
    draft_tokens = draft_tokens_1.unsqueeze(0).expand(batch, -1).contiguous()
    seed = torch.arange(batch, dtype=torch.int64, device="cuda")
    offset = torch.zeros(batch, dtype=torch.int64, device="cuda")
    return draft_probs, draft_tokens, target_probs, seed, offset


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    args = _build(s, seed_val=zlib.crc32(cell.why.encode()) % 2**31)
    draft_probs, draft_tokens, target_probs, seed, offset = args
    alpha, expected_num, _ = op.reference(*args)
    out_tokens_1, out_num_1 = op(*args)
    out_tokens_2, out_num_2 = op(*args)

    assert torch.equal(out_tokens_1, out_tokens_2) and torch.equal(out_num_1, out_num_2)
    assert out_tokens_1.shape == (s["batch"], s["num_draft"] + 1)
    assert out_num_1.shape == (s["batch"],)
    assert bool(((out_num_1 >= 1) & (out_num_1 <= s["num_draft"] + 1)).all())

    for row in range(s["batch"]):
        n = int(out_num_1[row])
        assert torch.equal(out_tokens_1[row, : n - 1], draft_tokens[row, : n - 1])
        assert 0 <= int(out_tokens_1[row, n - 1]) < s["vocab"]
        assert bool((out_tokens_1[row, n:] == -1).all())

    if s["mode"] == "exact_match":
        assert bool((alpha >= 0.9999).all())
        assert bool((out_num_1 == s["num_draft"] + 1).all())
        assert expected_num.mean().item() == pytest.approx(float(s["num_draft"] + 1), rel=1e-4)


def test_lossless_acceptance_and_marginal_distribution() -> None:
    rows, vocab = 16384, 64
    target_probs_1 = _probs(2, vocab, seed=8)
    draft_probs_1 = _probs(1, vocab, seed=7)
    g = torch.Generator(device="cuda").manual_seed(9)
    trial_tokens = torch.multinomial(draft_probs_1[0], rows, replacement=True, generator=g).int()

    draft_probs = draft_probs_1.unsqueeze(0).expand(rows, 1, vocab).contiguous()
    target_probs = target_probs_1.unsqueeze(0).expand(rows, 2, vocab).contiguous()
    draft_tokens = trial_tokens.unsqueeze(-1).contiguous()
    seed = torch.arange(rows, dtype=torch.int64, device="cuda")
    offset = torch.zeros(rows, dtype=torch.int64, device="cuda")

    tokens, num_tokens = op(draft_probs, draft_tokens, target_probs, seed, offset)
    _, _, first_p = op.reference(
        draft_probs[:1], draft_tokens[:1], target_probs[:1], seed[:1], offset[:1]
    )

    counts = torch.bincount(tokens[:, 0].long(), minlength=vocab).float()
    tv = 0.5 * (counts / rows - first_p[0]).abs().sum().item()
    assert tv < 0.025, f"first-token TV distance {tv:.4f}"

    expected_overlap = torch.minimum(draft_probs_1[0], target_probs_1[0]).sum().item()
    empirical_accept = (num_tokens == 2).float().mean().item()
    assert abs(empirical_accept - expected_overlap) < 0.02


def test_guard_refuses_oob_draft_token_ids() -> None:
    args = list(_build(op.CELLS[0].spec, seed_val=1))
    bad_ids = args[1].clone()
    bad_ids[0, 0] = op.CELLS[0].spec["vocab"]
    args[1] = bad_ids
    with pytest.raises(AssertionError, match="outside"):
        with validating(op):
            op(*args)
