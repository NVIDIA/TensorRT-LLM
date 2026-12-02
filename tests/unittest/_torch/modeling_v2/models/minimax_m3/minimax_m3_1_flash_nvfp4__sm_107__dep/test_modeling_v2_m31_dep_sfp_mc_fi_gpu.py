# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_SFP_MC_FI on an SM107 GPU: ``sfp_mc_fi.sampling_from_probs_mc_fi`` draws FlashInfer's
``sampling_from_probs(deterministic=True)`` tokens (the reference; int64 seed / offset tensors, one per row or one for
every row), equal except across a near-tie of u with a prefix sum (see _DRAW_EPS), on spread and frequency-skewed
rows at DEP's row counts (1 / 12 / 48, so ctas_per_row varies), with the drawn token in the first or the last chunk,
on FlashInfer's fallbacks (rows summing below u, all-zero rows), and on padding rows; one test over all of these
cases."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    sfp_mc_fi,
)


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(not _sm107(), reason="SM107 (Rubin) only")

VOCAB = 200064
CHUNK = 4096

# Tolerance (a draw): FlashInfer draws the first token whose fp32 prefix sum passes u (one Philox uniform per row, the
# same seed / offset on both sides). Each prefix sum is blocked (a few adds per thread, a 1024-thread scan, a running
# total over at most 49 tiles of 4096, at most 16 CTAs): under 128 roundings deep, so within 128 * 2**-24 = 2**-17 of
# the exact prefix sum of a row whose mass is <= 1, on the kernel and on FlashInfer alike. Two draws of one u can then
# differ only across a stretch of the row whose exact mass is below 2 * 2**-17 (u near-ties a prefix sum): where the
# tokens differ, the kernel's token must have p > 0 and the exact mass strictly between the two tokens must be
# <= 2**-16. A wrong tile or chunk order moves a draw across ~2e-2 of mass.
_DRAW_EPS = 2.0 * 2.0**-17


def _assert_same_draw(probs: torch.Tensor, got: torch.Tensor, want: torch.Tensor, what) -> None:
    """``got`` / ``want`` [rows] drawn from ``probs`` [rows, vocab]: equal, or apart by less than _DRAW_EPS of mass."""
    got, want = got.long().view(-1), want.long().view(-1)
    differ = got != want
    if not bool(differ.any()):
        return
    g, w = got[differ], want[differ]
    assert bool((g >= 0).all()) and bool((w >= 0).all()), (what, "a -1 draw against a token")
    p = probs.reshape(got.numel(), -1)[differ].double()
    assert bool((p.gather(1, g[:, None]) > 0).all()), (
        what,
        "the kernel drew a zero-probability token",
    )
    c = p.cumsum(dim=-1)
    lo, hi = torch.minimum(g, w), torch.maximum(g, w)
    between = c.gather(1, (hi - 1)[:, None]) - c.gather(1, lo[:, None])
    assert bool((between <= _DRAW_EPS).all()), (what, float(between.max()))


def _probs(rows, seed, mode="spread", temp=1.0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(rows, VOCAB, generator=gen, device="cuda") * 2.0
    if mode == "skewed":
        logits -= 0.3 * torch.log1p(torch.arange(VOCAB, device="cuda", dtype=torch.float32))
    elif mode in ("first", "last"):
        lo = 0 if mode == "first" else (VOCAB - 1) // CHUNK * CHUNK
        keep = torch.zeros(VOCAB, dtype=torch.bool, device="cuda")
        keep[lo : lo + CHUNK] = True
        logits = logits.masked_fill(~keep, float("-inf"))
    return torch.softmax(logits / temp, -1).contiguous()


def _seeds(rows, k):
    gen = torch.Generator(device="cuda").manual_seed(1000 + k)
    s = torch.randint(0, 2**62, (rows,), generator=gen, device="cuda", dtype=torch.int64)
    o = torch.randint(0, 2**40, (rows,), generator=gen, device="cuda", dtype=torch.int64)
    return s, o


def _flashinfer(probs, s, o):
    import flashinfer

    return flashinfer.sampling.sampling_from_probs(
        probs, deterministic=True, check_nan=False, generator=None, seed=s, offset=o
    ).to(torch.int32)


def _assert_same(probs, s, o):
    got = sfp_mc_fi.sampling_from_probs_mc_fi(probs, s, o)
    assert got is not None
    _assert_same_draw(probs, got, _flashinfer(probs, s, o), "token")
    return got


# Each case yields (probs, seed, offset, check): ``check`` (or None) asserts what the case is built to reach.


def _rows_case(rows, mode):
    """Spread or frequency-skewed rows at one of DEP's row counts."""
    for k in range(6):
        probs = _probs(rows, 10 * rows + k, mode, temp=(0.6, 0.8, 1.0)[k % 3])
        yield (probs, *_seeds(rows, k), None)


def _chunk_case(mode):
    """The drawn token in the first or the last chunk of the row."""
    probs = _probs(12, 500 + len(mode), mode)
    for k in range(4):
        yield (probs, *_seeds(12, 100 + k), None)


def _fallbacks_case():
    """FlashInfer's fallbacks: rows summing below u, all-zero rows (token 0), all mass on the last token."""
    base = _probs(12, 600)
    half = (base * 0.5).contiguous()
    zero = base.clone()
    zero[[2, 5, 9]] = 0.0
    last = torch.zeros_like(base)
    last[:, VOCAB - 1] = 1.0
    for probs in (half, zero, last):
        for k in range(4):
            yield (probs, *_seeds(12, 200 + k), None)
    yield (zero, *_seeds(12, 0), lambda got: bool((got[[2, 5, 9]] == 0).all()))


def _padding_case(mode):
    """CUDA-graph padding rows: one-hot or uniform rows among real ones."""
    probs = _probs(12, 700 + len(mode))
    pad = torch.tensor([3, 7, 10], device="cuda")
    if mode == "onehot":
        probs[pad] = 0.0
        probs[pad, 0] = 1.0
    else:
        probs[pad] = 1.0 / VOCAB
    for k in range(4):
        yield (probs, *_seeds(12, 300 + k), None)


_CASES = {
    **{
        f"rows{rows}-{mode}": (_rows_case, (rows, mode))
        for mode in ("spread", "skewed")
        for rows in (1, 12, 48)
    },
    "chunk-first": (_chunk_case, ("first",)),
    "chunk-last": (_chunk_case, ("last",)),
    "fallbacks": (_fallbacks_case, ()),
    "padding-onehot": (_padding_case, ("onehot",)),
    "padding-uniform": (_padding_case, ("uniform",)),
}


@pytest.mark.parametrize("case", list(_CASES))
def test_draws_flashinfer_tokens(case):
    build, args = _CASES[case]
    for probs, s, o, check in build(*args):
        got = _assert_same(probs, s, o)
        if check is not None:
            assert check(got), case
