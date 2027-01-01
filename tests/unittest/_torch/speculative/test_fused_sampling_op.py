# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Correctness of the fused sampling op against Torch references.

Semantic tests use a reference pipeline -- softmax, ``min_p_renorm_probs``, then
flashinfer's top-k and top-p renorm, the filter order ``docs/source/features/sampling.md``
documents.  A separate numerical-error matrix uses a mechanically independent pure-Torch
implementation, so sharing a backend cannot make the fused op and its oracle reproduce the
same arithmetic mistake.

What is deliberately NOT asserted: equality of sampled token *ids* against the flashinfer
path. The two consume their RNG differently, so identical ids are not expected; token
behavior is checked by support, determinism and distribution instead.
"""

from typing import Any

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.sampler.ops import custom as fused
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as fi
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import (
    GREEDY_TEMPERATURE_THRESHOLD,
    min_p_renorm_probs,
)

DISABLE_TOPK = torch.iinfo(torch.int32).max
DISABLE_TOPP = 1.0
DISABLE_MINP = 0.0

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA",
)


def _params(
    rows: int,
    *,
    device: str,
    temperature: float = 0.8,
    top_k: int | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row buffers in the disable-sentinel convention the op expects."""

    def col(value: float | None, default: float, dtype: torch.dtype) -> torch.Tensor:
        filled = torch.full((rows,), default, device=device, dtype=dtype)
        if value is not None:
            filled[:] = value
        return filled

    return (
        col(temperature, 1.0, torch.float32),
        col(top_k, DISABLE_TOPK, torch.int32),
        col(top_p, DISABLE_TOPP, torch.float32),
        col(min_p, DISABLE_MINP, torch.float32),
    )


def _reference_probs(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
) -> torch.Tensor:
    """TorchSampler's filter order: temperature+softmax, then min-p, top-k, top-p."""
    probs = torch.softmax(logits.float() / temperatures.unsqueeze(-1), dim=-1)
    if (min_ps > 0).any():
        probs = min_p_renorm_probs(probs, min_ps)
    if (top_ks < logits.shape[-1]).any():
        probs = fi.top_k_renorm_probs_op(probs, fi.sanitize_top_k(top_ks.clone(), logits.shape[-1]))
    if (top_ps < 1.0).any():
        probs = fi.top_p_renorm_probs_op(probs, top_ps)
    return probs


def _pure_torch_reference_probs(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
) -> torch.Tensor:
    """Independent Torch implementation of the documented filter pipeline.

    Unlike ``_reference_probs``, this does not call FlashInfer or any fused-op
    helper.  Keeping the oracle mechanically independent is important for measuring
    numerical error: a shared backend could otherwise reproduce the same mistake.
    The row loop is intentional -- this is a correctness oracle for small batches,
    not an implementation whose performance matters.
    """
    rows, vocab = logits.shape
    scaled_logits = logits.float() / temperatures.unsqueeze(-1)
    reference = []

    for row_idx in range(rows):
        row = torch.softmax(scaled_logits[row_idx], dim=-1)

        min_p = min_ps[row_idx]
        if min_p > 0:
            row = torch.where(row >= min_p * row.max(), row, 0.0)
            row = row / row.sum()

        top_k = int(top_ks[row_idx].item())
        if 0 < top_k < vocab:
            indices = torch.topk(row, top_k, sorted=False).indices
            filtered = torch.zeros_like(row)
            filtered.scatter_(0, indices, row[indices])
            row = filtered / filtered.sum()

        top_p = top_ps[row_idx]
        if top_p < 1:
            sorted_probs, sorted_indices = torch.sort(row, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            cutoff = torch.searchsorted(cumulative_probs, top_p, right=False)
            keep = torch.arange(vocab, device=logits.device) <= cutoff
            sorted_probs = torch.where(keep, sorted_probs, 0.0)
            filtered = torch.zeros_like(row)
            filtered.scatter_(0, sorted_indices, sorted_probs)
            row = filtered / filtered.sum()

        reference.append(row)

    return torch.stack(reference)


def _l1_per_row(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).abs().sum(-1)


def _print_probability_error(label: str, actual: torch.Tensor, expected: torch.Tensor) -> float:
    absolute_error = (actual - expected).abs()
    row_l1 = absolute_error.sum(-1)
    print(
        "REFERENCE_ERROR "
        f"case={label} max_abs={absolute_error.max().item():.9e} "
        f"max_row_l1={row_l1.max().item():.9e} "
        f"mean_row_l1={row_l1.mean().item():.9e} "
        f"support_mismatches="
        f"{(actual > 0).logical_xor(expected > 0).sum().item()}"
    )
    return row_l1.max().item()


def _rng(
    rows: int, device: str, seed: int = 7, offset: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.tensor([seed], dtype=torch.int64, device=device),
        torch.tensor([offset], dtype=torch.int64, device=device),
    )


@pytest.mark.parametrize(
    "rows,vocab",
    [
        (48, 4096),  # many rows: one CTA per row, for all three ops
        (
            2,
            151936,
        ),  # few rows, large vocabulary: the split path of the two ops that return probabilities
    ],
)
def test_greedy_rows_take_the_lowest_tied_argmax_and_the_one_hot(rows: int, vocab: int) -> None:
    """Rows at or below ``greedy_threshold`` get the lowest index among exactly tied maxima, and the
    one-hot of it as probabilities. Sampled rows in the same call are left alone. ``torch.randn``
    never ties, so the test plants the maxima at known indices.
    """
    dev = "cuda"
    torch.manual_seed(1)
    logits = torch.randn(rows, vocab, device=dev) * 3.0
    # Three bit-identical maxima per row, one third of the vocabulary apart, so they fall in different
    # vocabulary splits; the lowest index is nonzero and differs per row.
    gap = vocab // 3
    low = torch.linspace(1, vocab - 2 * gap - 1, rows, device=dev).long()
    tie_idx = torch.stack([low, low + gap, low + 2 * gap], dim=1)
    logits.scatter_(1, tie_idx, logits.max().item() + 1.0)
    greedy = torch.arange(rows, device=dev) % 2 == 0
    temps, top_ks, top_ps, min_ps = _params(rows, device=dev, top_p=0.9)
    temps[greedy] = (
        GREEDY_TEMPERATURE_THRESHOLD / 10
    )  # the sentinel speculative decoding gives a greedy row
    seed, offset = _rng(rows, dev)
    threshold = GREEDY_TEMPERATURE_THRESHOLD

    expected_token = low.int()
    expected_probs = torch.zeros(rows, vocab, device=dev).scatter_(1, low[:, None], 1.0)

    tokens = fused.fused_sample_from_logits(
        logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset, greedy_threshold=threshold
    )
    tokens_wp, probs_wp = fused.fused_sample_from_logits_with_probs(
        logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset, greedy_threshold=threshold
    )
    probs = fused.fused_compute_probs_from_logits(
        logits, temps, top_ks, top_ps, min_ps, greedy_threshold=threshold
    )
    for got in (tokens, tokens_wp):
        assert torch.equal(got[greedy], expected_token[greedy])
        # A sampled row still draws a valid token.
        assert ((got[~greedy] >= 0) & (got[~greedy] < vocab)).all()
    for got in (probs, probs_wp):
        assert torch.equal(got[greedy], expected_probs[greedy])
        torch.testing.assert_close(got[~greedy].sum(-1), torch.ones_like(got[~greedy][:, 0]))
        # A sampled row is not collapsed to one token: the three tied maxima share the nucleus.
        assert ((got[~greedy] > 0).sum(-1) > 1).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_neutral_row_is_plain_softmax(dtype: torch.dtype) -> None:
    """Every filter neutral: the op must reduce to temperature + softmax and nothing else.

    This is the row the 1.15x perf gate is about, so it is also the row whose correctness
    has to be beyond doubt -- any filtering here is a silent distribution change.
    """
    dev = "cuda"
    torch.manual_seed(0)
    logits = (torch.randn(16, 4096, device=dev) * 2.0).to(dtype)
    temps, top_ks, top_ps, min_ps = _params(16, device=dev)

    probs = fused.fused_compute_probs_from_logits(logits, temps, top_ks, top_ps, min_ps)
    expected = torch.softmax(logits.float() / temps.unsqueeze(-1), dim=-1)
    assert _l1_per_row(probs, expected).max().item() < 2e-5


def test_min_p_zero_changes_nothing() -> None:
    """min_p == 0 is the disable sentinel and must be bit-identical to not asking."""
    dev = "cuda"
    torch.manual_seed(0)
    logits = torch.randn(8, 8192, device=dev) * 2.0
    temps, top_ks, top_ps, min_ps = _params(8, device=dev)

    with_zero = fused.fused_compute_probs_from_logits(logits, temps, top_ks, top_ps, min_ps)
    neutral = torch.softmax(logits / temps.unsqueeze(-1), dim=-1)
    torch.testing.assert_close(with_zero, neutral, atol=1e-5, rtol=1e-4)


def test_min_p_one_keeps_only_the_argmax() -> None:
    """min_p == 1.0 is documented explicit-greedy: only p == p_max survives."""
    dev = "cuda"
    torch.manual_seed(0)
    logits = torch.randn(8, 4096, device=dev) * 3.0
    temps, top_ks, top_ps, min_ps = _params(8, device=dev, min_p=1.0)

    probs = fused.fused_compute_probs_from_logits(logits, temps, top_ks, top_ps, min_ps)
    assert torch.equal(probs.argmax(-1), logits.argmax(-1))
    torch.testing.assert_close(
        probs.max(-1).values, torch.ones(8, device=dev), atol=1e-5, rtol=1e-5
    )
    assert (probs > 0).sum(-1).max().item() == 1


def test_min_p_one_keeps_every_tied_maximum() -> None:
    """Tied maxima all survive min_p == 1.0; the filter is ``w >= minP``, not argmax.

    The neighbouring test uses ``torch.randn``, which never ties, so its single-survivor
    assertion cannot tell the two apart.
    """
    dev = "cuda"
    rows, vocab, ties = 4, 1024, 3
    torch.manual_seed(0)
    logits = torch.randn(rows, vocab, device=dev) * 3.0
    tie_idx = torch.stack([torch.randperm(vocab, device=dev)[:ties] for _ in range(rows)])
    # One bit-identical value per slot, so every tie scales to exactly w == 1.0.
    logits.scatter_(1, tie_idx, logits.max().item() + 1.0)
    temps, top_ks, top_ps, min_ps = _params(rows, device=dev, min_p=1.0)

    probs = fused.fused_compute_probs_from_logits(logits, temps, top_ks, top_ps, min_ps)

    expected = torch.zeros_like(probs)
    expected.scatter_(1, tie_idx, 1.0 / ties)
    torch.testing.assert_close(probs, expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(
        (probs > 0).sum(-1), torch.full((rows,), ties, device=dev, dtype=torch.int64)
    )

    # The token path must stay inside that support rather than collapsing to one index.
    seen = torch.zeros(rows, vocab, device=dev, dtype=torch.bool)
    for step in range(16):
        seed, offset = _rng(rows, dev, offset=step)
        tokens, _ = fused.fused_sample_from_logits_with_probs(
            logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset
        )
        seen.scatter_(1, tokens.long().unsqueeze(-1), True)
    assert not (seen & (expected == 0)).any(), "sampled a token outside the tie set"


@pytest.mark.parametrize(
    "top_k,top_p,min_p",
    [
        (50, None, None),
        (None, 0.9, None),
        (None, None, 0.05),
        (50, 0.9, None),
        (50, None, 0.05),
        (None, 0.9, 0.05),
        (50, 0.9, 0.05),
    ],
)
def test_filter_combinations_match_reference(
    top_k: int | None, top_p: float | None, min_p: float | None
) -> None:
    """Every combination, against the production pipeline.

    Bounded on total probability mass rather than pointwise: top-p's cutoff is not
    run-to-run reproducible right at the nucleus boundary, so a single boundary token can
    flip. That costs at most that token's mass, while a genuinely wrong filter moves
    O(0.1) -- orders of magnitude apart.
    """
    dev = "cuda"
    torch.manual_seed(0)
    logits = torch.randn(16, 16384, device=dev) * 2.0
    temps, top_ks, top_ps, min_ps = _params(16, device=dev, top_k=top_k, top_p=top_p, min_p=min_p)

    probs = fused.fused_compute_probs_from_logits(logits, temps, top_ks, top_ps, min_ps)
    expected = _reference_probs(logits, temps, top_ks, top_ps, min_ps)
    max_row_l1 = _print_probability_error(
        f"top_k={top_k},top_p={top_p},min_p={min_p}", probs, expected
    )
    assert max_row_l1 < 2e-5
    torch.testing.assert_close(probs.sum(-1), torch.ones(16, device=dev), atol=1e-6, rtol=1e-6)


def test_mixed_batch_rows_are_independent() -> None:
    """The per-row skip is a claim, so it gets tested: a row's answer in a mixed batch
    must equal its answer computed alone."""
    dev = "cuda"
    torch.manual_seed(0)
    rows, vocab = 8, 8192
    logits = torch.randn(rows, vocab, device=dev) * 2.0

    temps = torch.full((rows,), 0.8, device=dev, dtype=torch.float32)
    top_ks = torch.full((rows,), DISABLE_TOPK, device=dev, dtype=torch.int32)
    top_ps = torch.full((rows,), DISABLE_TOPP, device=dev, dtype=torch.float32)
    min_ps = torch.full((rows,), DISABLE_MINP, device=dev, dtype=torch.float32)
    # A batch that mixes all four states the op can be in.
    top_ks[1] = 50
    top_ps[2] = 0.9
    min_ps[3] = 0.05
    top_ks[4], top_ps[4], min_ps[4] = 20, 0.8, 0.02

    batched = fused.fused_compute_probs_from_logits(logits, temps, top_ks, top_ps, min_ps)
    for r in range(rows):
        alone = fused.fused_compute_probs_from_logits(
            logits[r : r + 1].contiguous(),
            temps[r : r + 1].contiguous(),
            top_ks[r : r + 1].contiguous(),
            top_ps[r : r + 1].contiguous(),
            min_ps[r : r + 1].contiguous(),
        )
        torch.testing.assert_close(batched[r], alone[0], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("vocab", [65535, 65536, 65537])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_large_vocab_dispatch_boundary_matches_reference(dtype: torch.dtype, vocab: int) -> None:
    """Exercise both sides of the multi-CTA vocabulary boundary."""
    dev = "cuda"
    torch.manual_seed(0)
    rows = 4
    logits = (torch.randn(rows, vocab, device=dev) * 2.0).to(dtype)
    temps, top_ks, top_ps, min_ps = _params(rows, device=dev)
    # Keep row 1 neutral: odd vocab sizes make its output pointer unaligned and
    # exercise the scalar fallback in the multi-CTA probability-writing path.
    top_ps[0] = 0.9
    top_ks[2] = 50
    top_ks[3], top_ps[3], min_ps[3] = 50, 0.9, 0.05

    probs = fused.fused_compute_probs_from_logits(logits, temps, top_ks, top_ps, min_ps)
    expected = _reference_probs(logits, temps, top_ks, top_ps, min_ps)
    max_row_l1 = _print_probability_error(f"large_vocab,dtype={dtype}", probs, expected)
    assert max_row_l1 < 2e-5
    torch.testing.assert_close(probs.sum(-1), torch.ones(rows, device=dev), atol=1e-6, rtol=1e-6)

    seed, offset = _rng(rows, dev)
    tokens, probs_both = fused.fused_sample_from_logits_with_probs(
        logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset
    )
    torch.testing.assert_close(probs_both, probs, atol=1e-6, rtol=1e-5)
    assert (probs_both.gather(1, tokens.long().unsqueeze(-1)) > 0).all()


@pytest.mark.parametrize("rows", [1, 8, 31, 32, 33, 64])
def test_fp32_probability_error_against_pure_torch_reference(rows: int) -> None:
    """Measure fused-op error against an independent Torch oracle.

    The 128256-token vocabulary is representative of Llama 3.1. Rows 31/32/33
    exercise both sides of the multi-CTA row boundary, while row 64 covers its fallback.
    Rows cycle through every combination of min-p, top-k and top-p; the single-row
    case uses all three filters.  FP32 is intentional: both target and Eagle3 draft
    logits pass through ``LogitsProcessor``, which casts them before the production
    fused-op call.

    Keep the metric printout: the test threshold prevents regressions, while the raw
    values make it possible to judge whether that threshold is defensible.
    """
    dev = "cuda"
    vocab = 128256
    torch.manual_seed(20260903)
    # Production enters this op in FP32, where random continuous logits make exact
    # top-k/min-p ties vanishingly unlikely.  Top-p may still differ by its single
    # boundary token because the two implementations reduce mass in different orders;
    # that case is checked explicitly below instead of hidden by a wide L1 tolerance.
    logits = torch.randn(rows, vocab, device=dev) * 2.0
    temperatures, top_ks, top_ps, min_ps = _params(rows, device=dev)

    temperatures.copy_(
        torch.tensor([0.7, 0.8, 1.0, 1.3], device=dev).repeat((rows + 3) // 4)[:rows]
    )
    filters = (
        ("neutral", None, None, None),
        ("min_p", None, None, 0.05),
        ("top_k", 50, None, None),
        ("top_p", None, 0.9, None),
        ("min_p_top_k", 50, None, 0.05),
        ("min_p_top_p", None, 0.9, 0.05),
        ("top_k_top_p", 50, 0.9, None),
        ("all_filters", 50, 0.9, 0.05),
    )
    if rows == 1:
        filters = (filters[-1],)
    row_filter_names = []
    for row_idx in range(rows):
        filter_name, top_k, top_p, min_p = filters[row_idx % len(filters)]
        row_filter_names.append(filter_name)
        if top_k is not None:
            top_ks[row_idx] = top_k
        if top_p is not None:
            top_ps[row_idx] = top_p
        if min_p is not None:
            min_ps[row_idx] = min_p

    actual = fused.fused_compute_probs_from_logits(logits, temperatures, top_ks, top_ps, min_ps)
    expected = _pure_torch_reference_probs(logits, temperatures, top_ks, top_ps, min_ps)
    absolute_error = (actual - expected).abs()
    row_l1 = absolute_error.sum(-1)
    support_difference = (actual > 0).logical_xor(expected > 0)
    support_mismatches = support_difference.sum().item()
    max_abs = absolute_error.max().item()
    mean_abs = absolute_error.mean().item()
    max_row_l1 = row_l1.max().item()
    mean_row_l1 = row_l1.mean().item()
    max_mass_error = (actual.sum(-1) - 1.0).abs().max().item()

    print(
        "NUMERIC_ERROR "
        f"dtype={logits.dtype} rows={rows} vocab={vocab} "
        f"max_abs={max_abs:.9e} mean_abs={mean_abs:.9e} "
        f"max_row_l1={max_row_l1:.9e} mean_row_l1={mean_row_l1:.9e} "
        f"max_tv={0.5 * max_row_l1:.9e} "
        f"support_mismatches={support_mismatches} "
        f"max_mass_error={max_mass_error:.9e}"
    )
    for filter_name in dict.fromkeys(row_filter_names):
        filter_rows = torch.tensor(
            [name == filter_name for name in row_filter_names], device=dev, dtype=torch.bool
        )
        filter_support_mismatches = (
            (actual[filter_rows] > 0).logical_xor(expected[filter_rows] > 0).sum().item()
        )
        print(
            "NUMERIC_FILTER "
            f"dtype={logits.dtype} rows={rows} filter={filter_name} "
            f"max_row_l1={row_l1[filter_rows].max().item():.9e} "
            f"mean_row_l1={row_l1[filter_rows].mean().item():.9e} "
            f"support_mismatches={filter_support_mismatches}"
        )

    # Measured on H100 against the independent oracle: max row-L1 was 8.01e-6.
    # Keep modest headroom for reduction-order variance, but reject errors hundreds
    # of times smaller than the old 5e-3 allowance.
    assert max_abs < 1e-5
    assert max_row_l1 < 2e-5
    assert max_mass_error < 1e-6

    # A top-p reduction may place the one cutoff token on the opposite side of 0.9.
    # No other filter is allowed a support mismatch, and top-p gets at most that one
    # boundary token per row -- not a blanket tolerance over the whole distribution.
    top_p_enabled = top_ps < 1.0
    assert not support_difference[~top_p_enabled].any()
    assert support_difference.sum(-1).max().item() <= 1


def test_sampled_tokens_lie_in_the_filtered_support() -> None:
    """A token the filters removed must never be sampled -- the failure that silently
    degrades output instead of raising."""
    dev = "cuda"
    torch.manual_seed(0)
    rows, vocab = 32, 8192
    logits = torch.randn(rows, vocab, device=dev) * 2.0
    temps, top_ks, top_ps, min_ps = _params(rows, device=dev, top_k=40, top_p=0.9, min_p=0.02)

    for step in range(8):
        seed, offset = _rng(rows, dev, offset=step)
        tokens, probs = fused.fused_sample_from_logits_with_probs(
            logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset
        )
        picked = probs.gather(1, tokens.long().unsqueeze(-1)).squeeze(-1)
        assert (picked > 0).all(), f"step {step} sampled a token outside the support"


def test_tokens_and_probs_agree_with_the_probs_only_op() -> None:
    """The rejection path takes tokens from one call and probs from another; if the two
    entry points filtered differently, acceptance would be computed against a
    distribution neither side sampled from."""
    dev = "cuda"
    torch.manual_seed(0)
    logits = torch.randn(16, 8192, device=dev) * 2.0
    temps, top_ks, top_ps, min_ps = _params(16, device=dev, top_k=50, top_p=0.9, min_p=0.05)
    seed, offset = _rng(16, dev)

    _, probs_both = fused.fused_sample_from_logits_with_probs(
        logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset
    )
    probs_only = fused.fused_compute_probs_from_logits(logits, temps, top_ks, top_ps, min_ps)
    torch.testing.assert_close(probs_both, probs_only, atol=1e-6, rtol=1e-5)


def test_split_sampler_preserves_rows_at_decode_batch_sizes() -> None:
    """Compare the SM103 verification and draft kernels with the generic split kernels."""
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("The fixed-width split kernels require SM103")

    dev = "cuda"
    vocab = 129280
    generator = torch.Generator(device=dev).manual_seed(7)
    logits = torch.randn(7, vocab, generator=generator, device=dev)
    # Exercise the scratch header, the split boundary and the final partial block.
    logits[0].fill_(-torch.inf)
    logits[0, [0, 1, 31]] = 0
    logits[1].fill_(-torch.inf)
    logits[1, [vocab // 8 - 1, vocab // 8, vocab - 1]] = 0
    temps, top_ks, top_ps, min_ps = _params(7, device=dev)
    seeds = torch.arange(7, device=dev, dtype=torch.int64)
    offsets = seeds * 32
    verify = logits.bfloat16()

    def sample(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        return fused.fused_sample_from_logits_with_probs(
            logits[:n],
            temps[:n],
            top_ks[:n],
            top_ps[:n],
            min_ps[:n],
            seed=seeds[:n],
            offset=offsets[:n],
        )

    # One extra row selects the generic kernels. Keep the same per-row Philox inputs.
    expected = fused.fused_compute_probs_from_logits(verify, temps, top_ks, top_ps, min_ps)
    expected_ids, expected_probs = sample(6)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
        actual = fused.fused_compute_probs_from_logits(
            verify[:6], temps[:6], top_ks[:6], top_ps[:6], min_ps[:6]
        )
        ids, probs = sample(5)
        torch.cuda.synchronize()
    names = [event.name for event in profile.events()]
    assert any("smallBatchSplitStatsKernel<__nv_bfloat16, true>" in name for name in names), names
    assert any("smallBatchSplitFinalizeKernel<float, true, true>" in name for name in names), names
    assert torch.equal(actual, expected[:6])
    assert torch.equal(ids, expected_ids[:5])
    assert torch.equal(probs, expected_probs[:5])


def test_same_seed_and_offset_reproduce_the_same_tokens() -> None:
    dev = "cuda"
    torch.manual_seed(0)
    logits = torch.randn(16, 4096, device=dev) * 2.0
    temps, top_ks, top_ps, min_ps = _params(16, device=dev, top_p=0.95)
    seed, offset = _rng(16, dev, seed=1234, offset=5)

    first = fused.fused_sample_from_logits(
        logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset
    )
    second = fused.fused_sample_from_logits(
        logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset
    )
    assert torch.equal(first, second)


def test_tiny_temperature_scales_logits_exactly() -> None:
    """At T=1e-8 a 1e-6 logit gap is 100 nats: the larger token must always win."""
    dev = "cuda"
    rows, vocab = 256, 4096
    logits = torch.full((rows, vocab), -1.0, device=dev)
    logits[:, 0] = 0.0
    logits[:, 1] = 1e-6
    temps, top_ks, top_ps, min_ps = _params(rows, device=dev, temperature=1e-8)
    seed, offset = _rng(rows, dev)

    tokens, probs = fused.fused_sample_from_logits_with_probs(
        logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset
    )
    assert (probs[:, 1] > 0.999).all()
    assert (tokens == 1).all()


@pytest.mark.parametrize("with_probs", [False, True], ids=["tokens", "with_probs"])
@pytest.mark.parametrize("rows", [4, 32])
@pytest.mark.parametrize("vocab", [4096, 65536])
@pytest.mark.parametrize(
    "filters",
    [
        pytest.param({}, id="neutral"),
        pytest.param({"top_p": 0.9}, id="top_p"),
        pytest.param({"top_k": 50}, id="top_k"),
        pytest.param({"top_k": 50, "top_p": 0.9}, id="top_k_top_p"),
        pytest.param({"min_p": 0.05}, id="min_p"),
    ],
)
def test_per_row_rng_ignores_row_position(
    filters: dict[str, Any], vocab: int, rows: int, with_probs: bool
) -> None:
    """Rows sharing logits, parameters and a per-row (seed, offset) draw the same token,
    whichever row they occupy. Only positions within one launch are compared: the kernel
    picks its algorithm by batch size, so a different row count may map the same draw
    elsewhere."""
    dev = "cuda"
    torch.manual_seed(0)
    logits = (torch.randn(1, vocab, device=dev) * 2.0).expand(rows, vocab).contiguous()
    temps, top_ks, top_ps, min_ps = _params(rows, device=dev, **filters)
    op = fused.fused_sample_from_logits_with_probs if with_probs else fused.fused_sample_from_logits

    out = op(
        logits,
        temps,
        top_ks,
        top_ps,
        min_ps,
        seed=torch.full((rows,), 1234, dtype=torch.int64, device=dev),
        offset=torch.full((rows,), 64, dtype=torch.int64, device=dev),
    )
    tokens = out[0] if with_probs else out
    assert isinstance(tokens, torch.Tensor)
    assert torch.equal(tokens, tokens[:1].expand(rows))


def test_shared_rng_separates_rows() -> None:
    dev = "cuda"
    torch.manual_seed(0)
    rows = 32
    logits = (torch.randn(1, 4096, device=dev) * 2.0).expand(rows, 4096).contiguous()
    temps, top_ks, top_ps, min_ps = _params(rows, device=dev, top_p=0.95)
    seed, offset = _rng(rows, dev, seed=1234)

    tokens = fused.fused_sample_from_logits(
        logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset
    )
    assert tokens.unique().numel() > 1


def test_sampling_follows_the_filtered_distribution() -> None:
    """Many draws over a small vocabulary should reproduce the probs the op reports.

    Chi-square would need a distributional table; the total-variation distance is enough
    to catch a sampler drawing from the wrong (e.g. unfiltered) distribution, which is
    the bug worth catching.
    """
    dev = "cuda"
    torch.manual_seed(0)
    vocab, draws = 64, 4096
    logits = (torch.randn(1, vocab, device=dev) * 1.5).expand(draws, vocab).contiguous()
    temps, top_ks, top_ps, min_ps = _params(draws, device=dev, temperature=1.0, min_p=0.05)

    # One row per draw, each with its own RNG subsequence, so a single call yields the
    # whole sample.
    seed = torch.tensor([99], dtype=torch.int64, device=dev)
    offset = torch.tensor([0], dtype=torch.int64, device=dev)
    tokens, probs = fused.fused_sample_from_logits_with_probs(
        logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset
    )

    counts = torch.bincount(tokens.long(), minlength=vocab).float() / draws
    tv = 0.5 * (counts - probs[0]).abs().sum().item()
    assert tv < 0.05, f"total-variation distance {tv:.3f} between draws and the reported probs"


def test_single_row_call_draws_the_per_row_stream() -> None:
    """A one-row call is per-row: the row draws what it would beside other rows."""
    dev = "cuda"
    torch.manual_seed(0)
    logits = torch.randn(1, 128, device=dev).expand(3, 128).contiguous()
    temps, top_ks, top_ps, min_ps = _params(3, device=dev, temperature=1.0, top_k=64)
    for offset in range(8):
        seeds = torch.tensor([1234, 42, 999], dtype=torch.int64, device=dev)
        offsets = torch.tensor([offset, 1 << 62, offset], dtype=torch.int64, device=dev)
        batched = fused.fused_sample_from_logits(
            logits, temps, top_ks, top_ps, min_ps, seed=seeds, offset=offsets
        )
        alone = fused.fused_sample_from_logits(
            logits[:1],
            temps[:1],
            top_ks[:1],
            top_ps[:1],
            min_ps[:1],
            seed=seeds[:1],
            offset=offsets[:1],
        )
        assert alone.item() == batched[0].item()


def test_consecutive_per_row_offsets_draw_independent_streams() -> None:
    """Per-row offsets one apart must not share draws: each names its own subsequence.

    Rows without top-k take the rejection path, which draws several values per row, so
    streams that overlapped would skew the sample away from the reported probs.
    """
    dev = "cuda"
    torch.manual_seed(0)
    vocab, draws = 64, 4096
    logits = (torch.randn(1, vocab, device=dev) * 1.5).expand(draws, vocab).contiguous()
    temps, top_ks, top_ps, min_ps = _params(draws, device=dev, temperature=1.0, top_p=0.9)
    expected = fused.fused_compute_probs_from_logits(logits, temps, top_ks, top_ps, min_ps)[0]

    tokens = fused.fused_sample_from_logits(
        logits,
        temps,
        top_ks,
        top_ps,
        min_ps,
        seed=torch.full((draws,), 99, dtype=torch.int64, device=dev),
        offset=torch.arange(draws, dtype=torch.int64, device=dev),
    )

    counts = torch.bincount(tokens.long(), minlength=vocab).float() / draws
    tv = 0.5 * (counts - expected).abs().sum().item()
    assert tv < 0.05, f"total-variation distance {tv:.3f} from the filtered distribution"


# --- The tokens-only rejection path ------------------------------------------------
#
# ``fused_sample_from_logits`` (tokens, no probs) does not solve for the cutoff at
# all: it draws from a superset of the kept set and retries until the draw lands inside.
# The tests above reach it only through ``test_same_seed_and_offset_reproduce_the_same_
# tokens``, and determinism says nothing about *which* distribution is reproduced -- so
# the ones below drive it directly, against the descent path's own probs.

# Rows without top-k take rejection; pure top-k keeps the descent. A small top-k + top-p
# batch uses the hybrid covered separately below, while these deliberately wide batches
# exercise its deterministic fallback. All routes are listed because they must agree on
# the distribution -- a routing change must fail here rather than quietly sample from a
# different set.
_REJECT_FILTERS = [
    pytest.param({}, id="neutral"),
    pytest.param({"top_p": 0.8}, id="top_p"),
    pytest.param({"min_p": 0.05}, id="min_p"),
    pytest.param({"min_p": 0.02, "top_p": 0.8}, id="min_p_top_p"),
    pytest.param({"top_k": 8}, id="top_k_descent"),
    pytest.param({"min_p": 0.02, "top_k": 16}, id="min_p_top_k_descent"),
    pytest.param({"top_k": 16, "top_p": 0.8}, id="top_k_top_p_descent"),
]


@pytest.mark.parametrize("filters", _REJECT_FILTERS)
def test_rejection_tokens_lie_in_the_filtered_support(filters: dict[str, Any]) -> None:
    """A rejection sampler that accepts too readily still returns a plausible token, so
    membership is the assertion that catches it."""
    dev = "cuda"
    torch.manual_seed(0)
    rows, vocab = 256, 4096
    logits = torch.randn(rows, vocab, device=dev) * 2.0
    temps, top_ks, top_ps, min_ps = _params(rows, device=dev, **filters)
    reference = fused.fused_compute_probs_from_logits(logits, temps, top_ks, top_ps, min_ps)

    for step in range(8):
        seed, offset = _rng(rows, dev, offset=step)
        tokens = fused.fused_sample_from_logits(
            logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset
        )
        picked = reference.gather(1, tokens.long().unsqueeze(-1)).squeeze(-1)
        assert (picked > 0).all(), f"step {step} sampled a token the filters removed"


@pytest.mark.parametrize("filters", _REJECT_FILTERS)
def test_rejection_tokens_follow_the_filtered_distribution(filters: dict[str, Any]) -> None:
    """The acceptance test decides *which* distribution the loop converges to; an
    off-by-one in it (``<`` vs ``<=`` against the count/mass target) keeps or drops the
    boundary token and shifts the distribution without ever leaving the support."""
    dev = "cuda"
    torch.manual_seed(0)
    vocab, draws = 64, 32768
    logits = (torch.randn(1, vocab, device=dev) * 1.5).expand(draws, vocab).contiguous()
    temps, top_ks, top_ps, min_ps = _params(draws, device=dev, temperature=1.0, **filters)

    seed = torch.tensor([99], dtype=torch.int64, device=dev)
    offset = torch.tensor([0], dtype=torch.int64, device=dev)
    tokens = fused.fused_sample_from_logits(
        logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset
    )
    expected = fused.fused_compute_probs_from_logits(logits, temps, top_ks, top_ps, min_ps)[0]

    counts = torch.bincount(tokens.long(), minlength=vocab).float() / draws
    tv = 0.5 * (counts - expected).abs().sum().item()
    assert tv < 0.05, f"total-variation distance {tv:.3f} from the filtered distribution"


def test_small_batch_top_k_top_p_hybrid_follows_filtered_distribution() -> None:
    """Rows <= 8 solve top-k, then reject only for top-p instead of descending twice.

    The large one-row-per-draw distribution test above intentionally exceeds that routing
    cutoff, so collect independent launches here to exercise the actual small-batch path.
    Offsets are spaced by the rejection-round budget so one launch cannot reuse another
    launch's later Philox draw.
    """
    dev = "cuda"
    torch.manual_seed(0)
    rows, vocab, steps = 8, 64, 1024
    logits = (torch.randn(1, vocab, device=dev) * 1.5).expand(rows, vocab).contiguous()
    temps, top_ks, top_ps, min_ps = _params(rows, device=dev, temperature=1.0, top_k=16, top_p=0.8)
    expected = fused.fused_compute_probs_from_logits(logits, temps, top_ks, top_ps, min_ps)[0]

    draws = []
    for step in range(steps):
        seed, offset = _rng(rows, dev, seed=99, offset=step * 32)
        draws.append(
            fused.fused_sample_from_logits(
                logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset
            )
        )

    tokens = torch.stack(draws).flatten().long()
    assert (expected[tokens] > 0).all(), "hybrid sampled a token outside the filtered support"
    counts = torch.bincount(tokens, minlength=vocab).float() / tokens.numel()
    tv = 0.5 * (counts - expected).abs().sum().item()
    assert tv < 0.05, f"total-variation distance {tv:.3f} from the filtered distribution"


@pytest.mark.parametrize(
    "filters",
    [pytest.param({"top_p": 1e-6}, id="top_p"), pytest.param({"top_k": 1}, id="top_k_descent")],
)
def test_rejection_converges_when_the_support_barely_shrinks(filters: dict[str, Any]) -> None:
    """The round budget's worst case: a near-flat row keeping exactly one token.

    Every rejection here removes only the weights at or below the draw, and on a flat row
    a draw is uniform over the support -- so the support halves per round rather than
    collapsing, which is the slowest descent the loop can be given. Both filters admit the
    argmax alone, so a budget that ran out would show up as a wrong token, not a slow one.
    """
    dev = "cuda"
    rows, vocab = 512, 4096
    # Distinct but nearly equal, so no tie lets the loop finish early.
    logits = (torch.arange(vocab, device=dev, dtype=torch.float32) * 1e-4).expand(rows, vocab)
    temps, top_ks, top_ps, min_ps = _params(rows, device=dev, temperature=1.0, **filters)

    for step in range(4):
        seed, offset = _rng(rows, dev, offset=step)
        tokens = fused.fused_sample_from_logits(
            logits.contiguous(), temps, top_ks, top_ps, min_ps, seed=seed, offset=offset
        )
        assert torch.equal(tokens.long(), torch.full_like(tokens.long(), vocab - 1))


def test_rejection_and_descent_keep_the_same_set() -> None:
    """Mixed batch: rows that take the rejection path and rows that fall through to the
    descent are dispatched per row, inside one launch. Both must sample from the set the
    probs-only op reports for that row."""
    dev = "cuda"
    torch.manual_seed(0)
    rows, vocab = 64, 4096
    logits = torch.randn(rows, vocab, device=dev) * 2.0
    temps, top_ks, top_ps, min_ps = _params(rows, device=dev)
    # Row r cycles through: neutral, top-k, top-p, min-p, and the top-k+top-p fallback.
    top_ks[1::5] = 32
    top_ps[2::5] = 0.7
    min_ps[3::5] = 0.05
    top_ks[4::5] = 32
    top_ps[4::5] = 0.7

    reference = fused.fused_compute_probs_from_logits(logits, temps, top_ks, top_ps, min_ps)
    for step in range(8):
        seed, offset = _rng(rows, dev, offset=step)
        tokens = fused.fused_sample_from_logits(
            logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset
        )
        picked = reference.gather(1, tokens.long().unsqueeze(-1)).squeeze(-1)
        assert (picked > 0).all(), f"step {step} sampled outside its row's support"
