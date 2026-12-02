# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_REJ_MC_FI on an SM107 GPU: ``rej_mc_fi``'s gathered and slot-indexed forms return FlashInfer's
``chain_speculative_sampling(deterministic=True)`` (the reference, as ``rejection_sampling_one_model`` calls it,
per-request int64 seed / offset) emitted + 1 counts and accepted draft tokens, and its resampled or bonus token except
across a near-tie of u with a prefix sum (see _DRAW_EPS), in one test over its cases: served-like
rows at DEP's batches (1 / 12 / 48, so ctas_per_row varies), every rejection position and the bonus row, padding rows,
and rejected rows without residual mass (token -1). FlashInfer adds each thread's residual across the vocabulary tiles
before one block reduction for the resampling total; uniform padding rows are where a different summation order shows.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    rej_mc_fi,
)


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(not _sm107(), reason="SM107 (Rubin) only")

VOCAB = 200064
K = 7
SLOTS = 64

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


def _probs(shape, gen, base=None):
    import flashinfer

    logits = torch.randn(*shape, generator=gen, device="cuda") * 2.0
    if base is not None:
        logits[..., : base.shape[-2], :] += base
    p = torch.softmax(logits.view(-1, VOCAB), -1)
    p = flashinfer.sampling.top_p_renorm_probs(p, 0.95)
    return p.view(*shape).contiguous(), logits


def _case(batch, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    draft, dlog = _probs((batch, K, VOCAB), gen)
    target, _ = _probs((batch, K + 1, VOCAB), gen, base=dlog * 1.5)
    ids = torch.multinomial(draft.view(-1, VOCAB), 1, generator=gen).view(batch, K).to(torch.int32)
    buf = torch.zeros(SLOTS, K, VOCAB, device="cuda")
    slot_ids = torch.randperm(SLOTS, generator=gen, device="cuda")[:batch].contiguous()
    buf[slot_ids] = draft
    return dict(draft=draft, ids=ids.contiguous(), target=target, buf=buf, slot_ids=slot_ids)


def _seeds(batch, k):
    gen = torch.Generator(device="cuda").manual_seed(1000 + k)
    s = torch.randint(0, 2**62, (batch,), generator=gen, device="cuda", dtype=torch.int64)
    o = torch.randint(0, 2**40, (batch,), generator=gen, device="cuda", dtype=torch.int64)
    return s, o


def _flashinfer(c, s, o, target=None):
    import flashinfer

    t = c["target"] if target is None else target
    b = c["ids"].shape[0]
    acc = torch.zeros(b, dtype=torch.int32, device="cuda")
    emi = torch.zeros(b, dtype=torch.int32, device="cuda")
    tok, _, emitted = flashinfer.sampling.chain_speculative_sampling(
        c["draft"],
        c["ids"],
        t,
        maybe_output_accepted_token_num=acc,
        maybe_output_emitted_draft_token_num=emi,
        deterministic=True,
        generator=None,
        seed=s,
        offset=o,
    )
    return tok, emitted + 1


def _assert_same(c, t, ref, got, what):
    """Counts and accepted tokens exact; the token at the first rejected position (or the bonus) a draw from the
    residual max(0, target - draft) there (the target row at the bonus position)."""
    assert got is not None
    tok, cnt = got[0].long(), got[1].long()
    ref_tok, ref_cnt = ref[0].long(), ref[1].long()
    # Tolerance: exact on the counts; each acceptance compares one Philox u (the same on both sides) with
    # target / draft, one fp32 division of the same two values: the two sides can disagree only when u lies within an
    # ulp or two of the ratio (about 2**-22 of the unit interval), so over this test's few thousand decisions the fixed
    # seeds hit no such near-tie (chance below 1e-3); a count mismatch is a wrong comparison or position, not a
    # rounding.
    assert torch.equal(cnt, ref_cnt), what
    rows = torch.arange(cnt.numel(), device=cnt.device)
    pos = cnt - 1
    drawn = torch.arange(K + 1, device=cnt.device)[None, :] == pos[:, None]
    # Tolerance: exact; the accepted draft tokens and the -1 past the draw are copies, placed by the counts above.
    assert torch.equal(tok[~drawn], ref_tok[~drawn]), what
    target = t[rows, pos].double()
    draft = torch.zeros_like(target)
    rejected = pos < K
    draft[rejected] = c["draft"][rows[rejected], pos[rejected]].double()
    residual = (target - draft).clamp_min(0.0)
    mass = residual.sum(dim=-1, keepdim=True)
    _assert_same_draw(
        residual / mass.clamp_min(1e-300), tok[rows, pos], ref_tok[rows, pos], (what, "drawn token")
    )


def _both_forms(c, s, o, target=None):
    t = c["target"] if target is None else target
    gathered = rej_mc_fi.chain_spec_mc_fi(c["draft"], c["ids"], t, s, o)
    slots = rej_mc_fi.chain_spec_mc_fi_slots(c["buf"], c["slot_ids"], K, c["ids"], t, s, o)
    return gathered, slots


# Each case yields (case dict, target probs, seed, offset, check): ``check`` (or None) asserts on FlashInfer's
# (tokens, emitted + 1) that the case reaches what it is built for.


def _served_like_case(batch):
    """Served-like rows at one of DEP's batches."""
    c = _case(batch, 10 * batch)
    for k in range(8):
        yield (c, c["target"], *_seeds(batch, k), None)


def _rejection_position_case():
    """Every rejection position r (the draft rows before r accepted, row r rejected) and the bonus row (r = K)."""
    c = _case(12, 777)
    rows = torch.arange(12, device="cuda")
    for r in range(K + 1):
        t = c["target"].clone()
        for i in range(K):
            tok = c["ids"][:, i].long()
            if i < r:
                t[rows, i, tok] = c["draft"][rows, i, tok] * 2.0 + 1.0e-3
            elif i == r:
                t[rows, i, tok] = 0.0
        for k in range(2):
            yield (
                c,
                t,
                *_seeds(12, 100 + k),
                lambda ref, r=r: bool((ref[1] == min(r, K) + 1).all()),
            )


def _padding_case(mode):
    """CUDA-graph padding rows: uniform or one-hot draft and target rows among real ones."""
    c = _case(12, 900 + len(mode))
    pad = torch.tensor([3, 7, 10], device="cuda")
    if mode == "uniform":
        c["draft"][pad] = 1.0 / VOCAB
        c["target"][pad] = 1.0 / VOCAB
    else:
        c["draft"][pad] = 0.0
        c["draft"][pad, :, 0] = 1.0
        c["target"][pad] = 0.0
        c["target"][pad, :, 0] = 1.0
    c["ids"][pad] = 0
    c["buf"][c["slot_ids"]] = c["draft"]
    for k in range(4):
        yield (c, c["target"], *_seeds(12, 200 + k), None)


def _no_residual_mass_case():
    """Rows rejected at position 2 whose residual has no mass at all: FlashInfer's token -1."""
    c = _case(12, 555)
    rows = torch.arange(12, device="cuda")
    r = 2
    t = c["target"].clone()
    for i in range(r):
        tok = c["ids"][:, i].long()
        t[rows, i, tok] = c["draft"][rows, i, tok] * 2.0 + 1.0e-3
    t[:, r] = c["draft"][:, r] * 0.5
    t[rows, r, c["ids"][:, r].long()] = 0.0
    yield (
        c,
        t,
        *_seeds(12, 8),
        lambda ref: bool((ref[0][:, r] == -1).all()) and bool((ref[1] == r + 1).all()),
    )


_CASES = {
    **{f"served-batch{b}": (_served_like_case, (b,)) for b in (1, 12, 48)},
    "every-rejection-position": (_rejection_position_case, ()),
    "padding-uniform": (_padding_case, ("uniform",)),
    "padding-onehot": (_padding_case, ("onehot",)),
    "no-residual-mass": (_no_residual_mass_case, ()),
}


@pytest.mark.parametrize("case", list(_CASES))
def test_both_forms_sample_like_flashinfer(case):
    build, args = _CASES[case]
    for c, t, s, o, check in build(*args):
        ref = _flashinfer(c, s, o, target=t)
        if check is not None:
            assert check(ref), case
        for form, got in zip(("gathered", "slots"), _both_forms(c, s, o, target=t)):
            _assert_same(c, t, ref, got, (case, form))
