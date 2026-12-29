# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""fast_topp_sm90 against the FP64 top-p reference, its draws against its own probabilities, and
its bit-for-bit reproducibility (repeat, row position, stream and workspace).

A cell's expected distribution comes from the op's own reference on the CPU, on every test that
compares against it. Its two knife-edge cuts come from one pass over each row's weights; they
are kept only for the cells that the fused-op comparison reuses. At a top-p cut the op's FP32
weights and the reference's FP64 weights can keep different tokens, so the comparison takes
either set on the knife edge. The cutoff cell checks that the op keeps one of the two sets. The
top-k tie cell checks that a top-k of 1 keeps the first of two logits whose FP32 exponents
differ, where the fused op's `__expf` weights can tie them."""

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.sampling.fast_topp_sm90 import (
    MAX_ROWS,
    MAX_VOCAB,
    MIN_VOCAB,
    FastTopPSampler,
    FastTopPWorkspace,
    exact_probs,
    exact_probs_cuts,
    fast_topp_sm90,
    fixed_point_scale,
    supports,
)
from tensorrt_llm._torch.pyexecutor.sampler.ops.custom import UNSEEDED_OFFSET_BASE

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

DEV = "cuda"
# The speculative sampler's greedy threshold (GREEDY_TEMPERATURE_THRESHOLD).
GREEDY = 1e-4
# The top-p cut is compared against references cut at top_p * (1 -+ this): a cumulative mass
# within it of the target is a knife edge that the kernels' fixed-point masses may resolve
# either way.
EDGE = 1e-4
# log2(e), rounded to FP32 by the multiply of an exponent, as in the op.
LOG2E = 1.4426950408889634
# The cells the fused-op comparison reuses, and the inputs and cuts kept for them.
FUSED_CELLS = 3
_kept_cuts: dict[int, tuple] = {}

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="fast_topp_sm90 is certified on SM90",
)


def _why(cell: Cell) -> str:
    return cell.why


def _cycle(values, rows):
    return [values[r % len(values)] for r in range(rows)]


def _inputs(cell: Cell, device) -> list:
    """(logits, temperatures, top_ks, top_ps, min_ps, seed, offset) of a cell on `device`."""
    spec = cell.spec
    rows, vocab = spec["rows"], spec["vocab"]
    gen = torch.Generator().manual_seed(cell.seed_base())
    kind = spec.get("logits", "randn")
    # Scale 4: a few hundred to a few thousand tokens carry the top-p mass at T=1.
    logits = torch.randn((rows, vocab), generator=gen) * 4.0
    if kind == "ties":
        # 24 distinct values, each held by thousands of tokens: every cut lands inside a tie.
        logits = torch.randint(0, 24, (rows, vocab), generator=gen).float() * 0.5
    elif kind == "padding":
        logits = torch.zeros((rows, vocab))
        logits[1, 0] = 1.0e4
    elif kind == "nonfinite":
        logits[0, ::7] = float("-inf")
        logits[1::2, 3] = float("nan")
        logits[2] = float("-inf")
        # Greedy row 4 is -inf with a NaN at index 0. A NaN counts as -inf, so its argmax is 0.
        logits[4] = float("-inf")
        logits[4, 0] = float("nan")
    elif kind == "near tie":
        # FP32 rounds 2**-24 - 4 to -4, so logits 0 and 2**-24 get one exponent.
        logits = logits - 40.0
        logits[:, 0], logits[:, 5], logits[:, 9] = 4.0, 0.0, 2.0**-24
    elif kind == "scaled tie":
        # At T = 3/16384 the scaled logits are 131072 apart by 1/96, which FP32 rounds to 1/64.
        logits = torch.full((rows, vocab), float("-inf"))
        logits[:, 0], logits[:, 1] = 24.0, 24.0 + 2.0**-19
    elif kind == "base-2 tie":
        # FP32 rounds both products with log2(e) to -2.1640429496765137; exp tells them apart.
        logits = torch.full((rows, vocab), float("-inf"))
        logits[:, 0], logits[:, 1], logits[:, 2] = 0.0, -1.5 - 2.0**-22, -1.5 - 3 * 2.0**-23
    elif kind == "two maxima":
        logits = torch.full((rows, vocab), float("-inf"))
        logits[:, 0], logits[:, 1] = 0.0, 0.0
    elif kind in ("cutoff", "top-k tie"):
        # The weight of -2**-26 is 1 - 1.5e-8 in FP64, below half an FP32 unit from 1.
        logits = torch.full((rows, vocab), float("-inf"))
        logits[:, 0], logits[:, 1] = 0.0, -(2.0**-26)
    logits = logits.to(getattr(torch, spec.get("dtype", "float32")))
    temps = torch.tensor(_cycle(spec["temps"], rows), dtype=torch.float32)
    top_ks = torch.tensor(_cycle(spec.get("top_ks", (0,)), rows), dtype=torch.int32)
    top_ps = torch.tensor(_cycle(spec["top_ps"], rows), dtype=torch.float32)
    min_ps = torch.tensor(_cycle(spec.get("min_ps", (0.0,)), rows), dtype=torch.float32)
    seed = torch.randint(0, 1 << 62, (rows,), generator=gen, dtype=torch.int64)
    offset = torch.arange(rows, dtype=torch.int64) * 97 + 5
    return [t.to(device) for t in (logits, temps, top_ks, top_ps, min_ps, seed, offset)]


def _threshold(index: int) -> float:
    """A cell's greedy threshold: the speculative sampler's unless the cell names another."""
    return fast_topp_sm90.CELLS[index].spec.get("greedy_threshold", GREEDY)


def _weights(logits, temps, threshold) -> torch.Tensor:
    """The FP64 weights 2**e of the FP32 exponents e = (x / T - max) * log2(e), rounded as the
    kernels round them (greedy rows, at or below `threshold` in FP32: raw logits)."""
    x = logits.float()
    t = temps.float()[:, None]
    inv = 1.0 / torch.where(t > 0.0, t, torch.full_like(t, 1e-6))
    z = torch.where(t <= threshold, x, x * inv)
    z = torch.where(torch.isnan(z), torch.full_like(z, float("-inf")), z)
    e = (z - z.max(-1, keepdim=True).values) * torch.tensor(LOG2E, dtype=torch.float32)
    e = torch.where(torch.isnan(e), torch.full_like(e, float("-inf")), e)
    return torch.exp2(e.double())


def _expected(index: int) -> tuple:
    """A cell's inputs on the CPU, the op's reference distribution, and the cuts at
    top_p * (1 - EDGE) and top_p * (1 + EDGE) from one pass over each row's weights.

    The reference runs on every call, so a test that arms `certifying` drives it. The inputs and
    cuts of the first `FUSED_CELLS` cells, which the fused-op comparison reuses, are kept."""
    threshold = _threshold(index)
    if index in _kept_cuts:
        args, cuts = _kept_cuts[index]
    else:
        args = _inputs(fast_topp_sm90.CELLS[index], "cpu")
        cuts = tuple(exact_probs_cuts(*args[:5], threshold, (1.0 - EDGE, 1.0 + EDGE)))
        if index < FUSED_CELLS:
            _kept_cuts[index] = (args, cuts)
    _, reference = fast_topp_sm90.reference(*args[:5], None, None, threshold, None, False)
    return args, reference, cuts


def check_probs(probs, args, reference, bracket, threshold=GREEDY) -> None:
    """`probs` is the distribution `reference` gives, up to the top-p knife edge.

    The knife edge holds the tokens that the cut at top_p * (1 + EDGE) of `bracket` keeps and
    the cut at top_p * (1 - EDGE) drops. Off the edge, `probs` keeps a token exactly when
    `reference` does, unless the fixed point does not resolve the token's weight. On the tokens
    that both keep, the two are one distribution up to a factor per row. A knife-edge token
    that only `probs` keeps has the probability of the wider cut on that scale.
    """
    logits, temps = args[0].cpu(), args[1].cpu()
    # A distribution: FP32 [rows, vocab], every probability finite and nonnegative.
    assert probs.dtype == torch.float32 and probs.shape == logits.shape, (probs.dtype, probs.shape)
    assert bool((torch.isfinite(probs) & (probs >= 0)).all()), "a probability is not in [0, inf)"
    probs, reference = probs.cpu().double(), reference.cpu().double()
    lo, hi = bracket
    resolved = _weights(logits, temps, threshold) * fixed_point_scale(logits.shape[1]) >= 1.0
    kept, ref_kept = probs > 0, reference > 0
    off_edge = resolved & ((lo > 0) | (hi == 0))
    assert not bool((kept & (hi == 0)).any()), "a token outside the top-p set is kept"
    assert torch.equal(kept & off_edge, ref_kept & off_edge), "a token off the knife edge differs"
    both = kept & ref_kept
    assert bool(both.any(-1).all()), "a row keeps no token of the reference"

    def on_both(t):
        return t / torch.where(both, t, torch.zeros_like(t)).sum(-1, keepdim=True)

    zero = torch.zeros_like(probs)
    p, expected = on_both(probs), on_both(reference)
    torch.testing.assert_close(
        torch.where(both, p, zero), torch.where(both, expected, zero), rtol=2e-5, atol=1e-9
    )
    extra = kept & ~ref_kept
    torch.testing.assert_close(
        torch.where(extra, p, zero), torch.where(extra, on_both(hi), zero), rtol=2e-5, atol=1e-9
    )
    torch.testing.assert_close(probs.sum(-1), torch.ones_like(probs[:, 0]), rtol=0, atol=1e-5)


def check_tokens(tokens, probs, args, threshold=GREEDY) -> None:
    """Each token has positive probability in `probs`, and a greedy row draws its argmax."""
    rows = probs.shape[0]
    assert tokens.dtype == torch.int32 and tokens.shape == (rows,), (tokens.dtype, tokens.shape)
    tokens, probs = tokens.cpu().long(), probs.cpu()
    logits, temps = args[0].cpu(), args[1].cpu()
    assert bool((probs.gather(1, tokens[:, None]) > 0).all()), "a token outside the kept set"
    # As in the reference, a NaN logit is -inf, and the infinities stay.
    argmax = logits.double().masked_fill(torch.isnan(logits), float("-inf")).argmax(-1)
    greedy = temps <= threshold
    assert torch.equal(tokens[greedy], argmax[greedy])


@requires_sm90
@pytest.mark.parametrize(
    "index",
    # The cell of MAX_ROWS rows holds 8.4 million logits and runs post-merge.
    [
        pytest.param(i, marks=pytest.mark.post_merge) if c.spec["rows"] == MAX_ROWS else i
        for i, c in enumerate(fast_topp_sm90.CELLS)
    ],
    ids=[_why(c) for c in fast_topp_sm90.CELLS],
)
def test_fast_topp_sm90_cells(index: int, certifying) -> None:  # noqa: F811
    certifying(fast_topp_sm90)
    cpu_args, reference, bracket = _expected(index)
    threshold = _threshold(index)
    args = [t.to(DEV) for t in cpu_args]
    ws = FastTopPWorkspace(torch.device(DEV))
    tokens, probs = fast_topp_sm90(*args, threshold, ws, True)
    assert tokens.device == probs.device == args[0].device
    check_probs(probs, cpu_args, reference, bracket, threshold)
    check_tokens(tokens, probs, cpu_args, threshold)
    kind = fast_topp_sm90.CELLS[index].spec.get("logits")
    if kind == "cutoff":
        # The reference keeps token 0 alone, and the wider cut keeps tokens 0 and 1 at about 0.5
        # each. The op keeps one of these two sets, whichever its FP32 weights give.
        wider = bracket[1]
        assert reference[0, 1] == 0 and wider[0, 1] > 0
        kept = probs[0, :2].cpu().double()
        assert any(
            torch.allclose(kept, cut[0, :2].double(), rtol=2e-5) for cut in (reference, wider)
        )
    if kind == "top-k tie":
        # The two FP32 exponents differ, so a top-k of 1 keeps token 0 alone in the op and in
        # the reference. The fused op compares its `__expf` weights, which can tie them.
        assert probs[0, :2].tolist() == [1.0, 0.0] and reference[0, :2].tolist() == [1.0, 0.0]
    # The same call again, and the probabilities alone: bit for bit.
    again_tokens, again = fast_topp_sm90(*args, threshold, ws, True)
    no_tokens, probs_only = fast_topp_sm90(*args[:5], None, None, threshold, ws, False)
    assert no_tokens is None
    assert torch.equal(again_tokens, tokens)
    assert torch.equal(again.view(torch.int32), probs.view(torch.int32))
    assert torch.equal(probs_only.view(torch.int32), probs.view(torch.int32))


def _one_distribution(temp: float, top_p: float) -> tuple:
    """MAX_ROWS equal rows of 262272 logits, and their filters."""
    rows, vocab = MAX_ROWS, 262272
    gen = torch.Generator().manual_seed(1234)
    row = torch.randn(vocab, generator=gen) * 4.0
    logits = row.expand(rows, vocab).contiguous().to(DEV)
    temps = torch.full((rows,), temp, device=DEV)
    top_ks = torch.zeros((rows,), dtype=torch.int32, device=DEV)
    top_ps = torch.full((rows,), top_p, device=DEV)
    min_ps = torch.zeros((rows,), device=DEV)
    return logits, temps, top_ks, top_ps, min_ps


def _chi_square_critical(dof: int, z: float = 4.265) -> float:
    """Wilson-Hilferty upper quantile of chi-square (z = 4.265: one-sided 1e-5)."""
    a = 2.0 / (9.0 * dof)
    return dof * (1.0 - a + z * math.sqrt(a)) ** 3


@requires_sm90
@pytest.mark.post_merge
@pytest.mark.parametrize("temp, top_p", [(1.0, 0.95), (0.6, 0.9)])
def test_fast_topp_sm90_draws_follow_probs(temp: float, top_p: float) -> None:
    """Tokens of many offsets on one distribution pass a chi-square test against its probs, and
    every row of a call has the same probabilities."""
    filters = _one_distribution(temp, top_p)
    rows, vocab = filters[0].shape
    seed = torch.full((rows,), 42, dtype=torch.int64, device=DEV)
    ws = FastTopPWorkspace(torch.device(DEV))
    counts = torch.zeros(vocab, dtype=torch.float64)
    probs = None
    for c in range(250):
        offset = torch.arange(rows, dtype=torch.int64, device=DEV) + c * rows
        tokens, probs = fast_topp_sm90(*filters, seed, offset, GREEDY, ws, True)
        counts += torch.bincount(tokens.long().cpu(), minlength=vocab).double()
    assert torch.equal(probs.view(torch.int32), probs[:1].expand_as(probs).view(torch.int32))
    p = probs[0].double().cpu()
    assert float(counts[p == 0].sum()) == 0.0
    n = counts.sum()
    expected = p * n
    big = expected >= 5.0
    observed = torch.cat([counts[big], counts[~big].sum()[None]])
    expect = torch.cat([expected[big], expected[~big].sum()[None]])
    keep = expect > 0
    chi2 = float(((observed[keep] - expect[keep]) ** 2 / expect[keep]).sum())
    dof = int(keep.sum()) - 1
    assert chi2 < _chi_square_critical(dof), (chi2, dof)


@requires_sm90
def test_fast_topp_sm90_draws_follow_each_rows_state() -> None:
    """Reversing the offsets of equal rows reverses their tokens, so a row's draw follows its
    (seed, offset) to any row position. Reversing distinct seeds at one offset reverses the
    tokens too, so each row reads its own seed. A per-row offset past 32 bits gives other tokens
    from the same probabilities. The draws read the seed as well as the offset, with per-row and
    with shared state. Under shared state the equal rows draw apart, and another shared offset
    gives other draws."""
    filters = _one_distribution(1.0, 0.95)
    rows = filters[0].shape[0]
    seed = torch.full((rows,), 42, dtype=torch.int64, device=DEV)
    offset = torch.arange(rows, dtype=torch.int64, device=DEV) * 7
    ws = FastTopPWorkspace(torch.device(DEV))
    fwd, probs = fast_topp_sm90(*filters, seed, offset, GREEDY, ws, True)
    assert fwd.unique().numel() > 1, fwd
    rev, _ = fast_topp_sm90(*filters, seed, offset.flip(0), GREEDY, ws, True)
    assert torch.equal(rev, fwd.flip(0))
    # Distinct seeds at one offset: a kernel that read the first row's seed for every row would
    # draw one token for all the equal rows.
    seeds = torch.arange(rows, dtype=torch.int64, device=DEV) * 1_000_003 + 11
    same = torch.full((rows,), 5, dtype=torch.int64, device=DEV)
    by_seed, _ = fast_topp_sm90(*filters, seeds, same, GREEDY, ws, True)
    assert by_seed.unique().numel() > 1, by_seed
    flipped, _ = fast_topp_sm90(*filters, seeds.flip(0), same, GREEDY, ws, True)
    assert torch.equal(flipped, by_seed.flip(0))
    # The engine starts the offsets of unseeded draws at `UNSEEDED_OFFSET_BASE` (1 << 62). Bit 62
    # gives other tokens from the same probabilities. A draw that read only the low 32 bits of the
    # offset would repeat all 32 tokens. Each row repeats with at most the largest probability,
    # 0.041, so independent draws repeat all 32 with probability below 0.041**32.
    far, far_probs = fast_topp_sm90(*filters, seed, offset + UNSEEDED_OFFSET_BASE, GREEDY, ws, True)
    assert torch.equal(far_probs.view(torch.int32), probs.view(torch.int32))
    assert not torch.equal(far, fwd)
    for state_seed, state_offset in ((seed, offset), (seed[:1], offset[:1])):
        other = torch.full_like(state_seed, 43)
        first, _ = fast_topp_sm90(*filters, state_seed, state_offset, GREEDY, ws, True)
        reseeded, _ = fast_topp_sm90(*filters, other, state_offset, GREEDY, ws, True)
        assert not torch.equal(reseeded, first)
    # The largest probability of the distribution is 0.04, so independent draws of the 32 equal
    # rows give more than 16 tokens; draws that ignored the row index would give one.
    shared, _ = fast_topp_sm90(*filters, seed[:1], offset[:1], GREEDY, ws, True)
    assert shared.unique().numel() > rows // 2, shared.unique().numel()
    moved, _ = fast_topp_sm90(*filters, seed[:1], offset[:1] + 1, GREEDY, ws, True)
    assert not torch.equal(moved, shared)


@requires_sm90
def test_fast_topp_sm90_streams_and_workspaces_agree() -> None:
    """The op on another stream with its own workspace (what another rank holding the logits
    computes) gives the result of the sampler bit for bit. The sampler runs after `warm_up`."""
    cell = fast_topp_sm90.CELLS[2]
    logits, temps, top_ks, top_ps, min_ps, seed, offset = _inputs(cell, DEV)
    sampler = FastTopPSampler(torch.device(DEV))
    sampler.warm_up(logits.shape[1])

    def run():
        tokens, probs = sampler.sample_with_probs(
            logits, temps, top_ks, top_ps, min_ps, seed=seed, offset=offset, greedy_threshold=GREEDY
        )
        target = sampler.compute_probs(
            logits, temps, top_ks, top_ps, min_ps, greedy_threshold=GREEDY
        )
        return tokens, probs, target

    eager = run()
    other = FastTopPSampler(torch.device(DEV))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        side = (
            *other.sample_with_probs(
                logits,
                temps,
                top_ks,
                top_ps,
                min_ps,
                seed=seed,
                offset=offset,
                greedy_threshold=GREEDY,
            ),
            other.compute_probs(logits, temps, top_ks, top_ps, min_ps, greedy_threshold=GREEDY),
        )
    torch.cuda.synchronize()
    for a, b in zip(side, eager):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))


@requires_sm90
def test_fast_topp_sm90_matches_the_fused_op() -> None:
    """The fused sampling op's distribution on the deployed rows, up to the top-p knife edge."""
    from tensorrt_llm._torch.pyexecutor.sampler.ops import custom as fused

    for index in range(FUSED_CELLS):
        cpu_args, reference, bracket = _expected(index)
        logits, temps, top_ks, top_ps, min_ps = (t.to(DEV) for t in cpu_args[:5])
        stock = fused.fused_compute_probs_from_logits(
            logits, temps, top_ks, top_ps, min_ps, greedy_threshold=GREEDY
        )
        ws = FastTopPWorkspace(torch.device(DEV))
        no_tokens, probs = fast_topp_sm90(
            logits, temps, top_ks, top_ps, min_ps, None, None, GREEDY, ws, False
        )
        assert no_tokens is None and probs.device == logits.device
        # On these deployed cells the fused op's distribution is the reference up to the top-p
        # knife edge, and so is the op's.
        check_probs(stock, cpu_args, reference, bracket)
        check_probs(probs, cpu_args, stock, bracket)


@pytest.mark.cpu_only
def test_fast_topp_sm90_supports_only_its_shapes() -> None:
    """The sampler declines what the op cannot take, from shapes, dtypes and devices alone."""
    ws = FastTopPWorkspace(torch.device("cpu"), max_rows=4)

    def args(rows=2, vocab=MIN_VOCAB, dtype=torch.float32, seeds=2):
        f32 = torch.float32
        return (
            torch.zeros((rows, vocab), dtype=dtype),
            torch.ones(rows, dtype=f32),
            torch.zeros(rows, dtype=torch.int32),
            torch.ones(rows, dtype=f32),
            torch.zeros(rows, dtype=f32),
            torch.zeros(seeds, dtype=torch.int64),
            torch.zeros(seeds, dtype=torch.int64),
        )

    assert supports(*args(), ws, True)
    assert supports(*args(rows=4, vocab=MAX_VOCAB, dtype=torch.bfloat16, seeds=1), ws, True)
    # The workspace holds 4 rows of 256 chunks of 2048 logits. Five rows with one Philox state
    # exceed only that limit.
    assert not supports(*args(rows=5, seeds=1), ws, True)
    assert not supports(*args(vocab=MAX_VOCAB + 1), ws, True)
    assert not supports(*args(seeds=3), ws, True)
    logits, temps, top_ks, top_ps, min_ps, seed, offset = args()
    strided = torch.zeros((2, 2 * MIN_VOCAB))[:, ::2]
    assert not supports(strided, temps, top_ks, top_ps, min_ps, seed, offset, ws, True)
    assert not supports(logits, temps, None, top_ps, min_ps, seed, offset, ws, True)
    assert not supports(logits, temps, top_ks, top_ps, min_ps, None, None, ws, True)
    assert supports(logits, temps, top_ks, top_ps, min_ps, None, None, ws, False)
    assert not supports(logits, temps.double(), top_ks, top_ps, min_ps, seed, offset, ws, True)
    # Meta tensors stand for logits or filters on another device than the workspace.
    assert not supports(logits.to("meta"), temps, top_ks, top_ps, min_ps, seed, offset, ws, True)
    assert not supports(logits, temps.to("meta"), top_ks, top_ps, min_ps, seed, offset, ws, True)
    # Without a Philox state the sampler declines, as the fused op's defaults leave it.
    sampler = FastTopPSampler(torch.device("cpu"), max_rows=4)
    assert sampler.sample_with_probs(logits, temps, top_ks, top_ps, min_ps) is None
    for vocab in (MIN_VOCAB, 262272, MAX_VOCAB):
        assert vocab * fixed_point_scale(vocab) <= 2.0**62


@pytest.mark.cpu_only
def test_exact_probs_keeps_ties_and_orders_the_filters() -> None:
    """The reference's semantics on hand-sized rows: ties at a cut are kept, ties of FP32
    exponents among them, min-p then top-k then top-p over the survivors, greedy rows one-hot at
    the lowest maximal index, and the greedy threshold compared in FP32."""
    f64 = torch.float64
    weights = torch.tensor([[0.4, 0.2, 0.2, 0.1, 0.1], [0.5, 0.2, 0.2, 0.05, 0.05]])
    logits = torch.log(weights)
    temps = torch.ones(2)
    no_k = torch.zeros(2, dtype=torch.int32)
    no_p = torch.ones(2)
    no_m = torch.zeros(2)
    # top_p 0.5: 0.4 alone does not exceed 0.5, so the 0.2 tie joins in full.
    probs = exact_probs(logits, temps, no_k, torch.full((2,), 0.5), no_m, GREEDY)
    expected = torch.tensor([0.5, 0.25, 0.25, 0, 0], dtype=f64)
    torch.testing.assert_close(probs[0], expected, rtol=1e-6, atol=1e-9)
    # top_k 2 keeps the tie at the second weight; top_p 0.6 of those three keeps all three.
    top_k = torch.full((2,), 2, dtype=torch.int32)
    probs = exact_probs(logits, temps, top_k, torch.full((2,), 0.6), no_m, GREEDY)
    expected = torch.tensor([5 / 9, 2 / 9, 2 / 9, 0, 0], dtype=f64)
    torch.testing.assert_close(probs[1], expected, rtol=1e-6, atol=1e-9)
    # min_p 0.3 of the maximum weight keeps 0.5, 0.2 and 0.2 of row 1 (0.05 < 0.3 * 0.5).
    probs = exact_probs(logits, temps, no_k, no_p, torch.full((2,), 0.3), GREEDY)
    assert torch.equal(probs[1] > 0, torch.tensor([True, True, True, False, False]))
    tied = torch.tensor([[1.0, 3.0, 3.0, 0.0, 0.0]] * 2)
    probs = exact_probs(tied, torch.tensor([0.0, 1.0]), no_k, torch.full((2,), 0.1), no_m, GREEDY)
    assert torch.equal(probs[0], torch.tensor([0, 1.0, 0, 0, 0], dtype=f64))
    torch.testing.assert_close(probs[1], torch.tensor([0, 0.5, 0.5, 0, 0], dtype=f64))
    # top-k, min-p and top-p compare FP32 exponents, as the kernels do. FP32 rounds 2**-24 - 4 to
    # -4, so logits 0 and 2**-24 below a maximum of 4 have one exponent: they tie for the second
    # place of a top-k of 2, both reach a min-p of their weight, and a top_p of 0.975, which the
    # FP64 masses reach between the two, keeps both.
    near = torch.tensor([[4.0, 0.0, 2.0**-24, -9.0, -9.0]] * 3)
    two_k = torch.tensor([2, 0, 0], dtype=torch.int32)
    exponents = ((near[0] - 4.0) * torch.tensor(LOG2E)).double()
    weight = float(torch.exp2(exponents[1]))
    ones, top_p = torch.ones(3), torch.tensor([1.0, 1.0, 0.975])
    probs = exact_probs(near, ones, two_k, top_p, torch.tensor([0.0, weight, 0.0]), GREEDY)
    kept = torch.exp2(exponents[:3])
    assert float(kept[0] + kept[2]) / float(torch.exp2(exponents).sum()) > 0.975
    torch.testing.assert_close(probs[:, :3], (kept / kept.sum()).expand(3, 3))
    assert torch.equal(probs[:, 3:], torch.zeros(3, 2, dtype=f64))
    # Logits -1.5 - 2**-22 and -1.5 - 3 * 2**-23 have one exponent in FP32, though their FP32
    # exponentials differ, so a top-k of 2 keeps them both beside the maximum.
    base2 = torch.tensor([[0.0, -1.5 - 2.0**-22, -1.5 - 3 * 2.0**-23, -9.0, -9.0]])
    assert torch.exp(base2[0, 1]) != torch.exp(base2[0, 2])
    one_k = torch.full((1,), 2, dtype=torch.int32)
    probs = exact_probs(base2, torch.ones(1), one_k, torch.ones(1), torch.zeros(1), GREEDY)
    assert torch.equal(probs[0] > 0, torch.tensor([True, True, True, False, False]))
    # The greedy threshold is compared in FP32, where 0.1 rounds up: a temperature of 0.1 is
    # greedy at a threshold of 0.1, and the next FP32 temperature is sampled.
    two = torch.tensor([[0.0, 0.0, -9.0, -9.0, -9.0]] * 2)
    probs = exact_probs(two, torch.tensor([0.1, 0.10000001]), no_k, no_p, no_m, 0.1)
    assert torch.equal(probs[0], torch.tensor([1.0, 0, 0, 0, 0], dtype=f64))
    torch.testing.assert_close(probs[1, :2], torch.full((2,), 0.5, dtype=f64))


@pytest.mark.cpu_only
def test_fast_topp_sm90_reference_draws_repeat() -> None:
    """The reference draws from its own distribution, the same tokens on every call, on the
    three rows of the cell of 33257 tokens."""
    args = _inputs(fast_topp_sm90.CELLS[4], "cpu")
    ws = FastTopPWorkspace(torch.device("cpu"), max_rows=8)
    tokens, probs = fast_topp_sm90.reference(*args, GREEDY, ws, True)
    check_tokens(tokens, probs, args)
    assert torch.equal(fast_topp_sm90.reference(*args, GREEDY, ws, True)[0], tokens)


@pytest.mark.cpu_only
def test_fast_topp_sm90_rejects_what_it_would_misread() -> None:
    """The kernels read the stored bits of their inputs, so a lazily negated view would give
    them other values. They write the workspace while they read the inputs. A sampled row whose
    finite logits overflow FP32 at 1 / T would have no weight. At an infinite temperature, a row
    with no finite logit falls back to another token than the reference's. A greedy row is not
    scaled."""
    ws = FastTopPWorkspace(torch.device("cpu"), max_rows=2)
    logits = torch.zeros((2, MIN_VOCAB))
    temps = torch.tensor([1.0, 0.5])
    filters = (torch.zeros(2, dtype=torch.int32), torch.full((2,), 0.9), torch.zeros(2))
    state = (torch.zeros(1, dtype=torch.int64), torch.zeros(1, dtype=torch.int64))

    def check(logits, temps, filters=filters, state=state, greedy=GREEDY):
        fast_topp_sm90.is_valid(logits, temps, *filters, *state, greedy, ws, True)

    check(logits, temps)
    with pytest.raises(AssertionError, match="no negated or conjugated view"):
        check(logits, torch._neg_view(temps))
    with pytest.raises(AssertionError, match="no byte with an input"):
        check(logits, ws.row_max[:2])
    with pytest.raises(AssertionError, match="no byte with an input"):
        check(logits, temps, state=(ws.st64[0, 0, :1], state[1]))
    # Logit 2**126 scales to 2**126 at T = 1, and to 2**127, the largest scaled logit taken,
    # at T = 0.5.
    logits[0, 1], logits[1, 2] = 2.0**126, 2.0**126
    check(logits, temps)
    logits[1, 2] = 2.0**127
    with pytest.raises(AssertionError, match=r"at most 2\*\*127"):
        check(logits, temps)
    # The same logits on a greedy row, and a -inf logit, are not scaled.
    check(logits, torch.tensor([1.0, 0.0]))
    logits[1, 2] = float("-inf")
    check(logits, temps)
    # Under the fused op's default greedy threshold of 0, the smallest normal temperature is
    # sampled: it scales logit 4 past 2**127, and a subnormal temperature is declined.
    tiny = torch.finfo(torch.float32).tiny
    check(logits, torch.tensor([1.0, tiny]), greedy=0.0)
    logits[1, 3] = 4.0
    with pytest.raises(AssertionError, match=r"at most 2\*\*127"):
        check(logits, torch.tensor([1.0, tiny]), greedy=0.0)
    check(logits, torch.tensor([1.0, tiny]))
    with pytest.raises(AssertionError, match="not a positive subnormal"):
        check(torch.zeros((2, MIN_VOCAB)), torch.tensor([1.0, tiny / 2]), greedy=0.0)
    # Above a greedy threshold of -1, a negative subnormal temperature scales by 1 / 1e-6.
    check(torch.zeros((2, MIN_VOCAB)), torch.tensor([1.0, -tiny / 2]), greedy=-1.0)
    # At T = +inf the kernels scale +inf at token 7 and -inf elsewhere to NaN, so the row has no
    # weight. The kernels then fall back to token 0, and the reference to token 7.
    banned = torch.full((2, MIN_VOCAB), float("-inf"))
    banned[:, 7] = float("inf")
    check(banned, temps)
    with pytest.raises(AssertionError, match="temperature is finite"):
        check(banned, torch.tensor([1.0, float("inf")]))
