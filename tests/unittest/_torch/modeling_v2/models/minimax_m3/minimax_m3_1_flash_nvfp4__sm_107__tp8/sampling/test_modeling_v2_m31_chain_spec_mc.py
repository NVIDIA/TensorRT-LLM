# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for REJ_MC: the spec sampler's chain speculative sampling as
``mv2_minimax_m3::minimax_m31_chain_speculative_sampling_mc`` through ``ops/sampling/m31_chain_spec_mc``.

It must equal its reference, the stock ``torch.ops.trtllm.chain_speculative_sampling``, in the token counts and the
accepted draft tokens exactly, and in the token drawn after them up to a CDF boundary within the sums' rounding (see
_check; realistic / same / far / ties / onehot drafts and targets, K7, the slot-gathered form). Outside its contract the
override declines."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.sampling import (
    m31_chain_spec_mc as entry,  # noqa: E501
)

CASES = ("realistic", "same", "far", "ties", "onehot")
op = entry.m31_chain_spec_mc


def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    assert entry.chain_spec_mc_op() is not None, (
        "this build has no minimax_m31_chain_speculative_sampling_mc"
    )
    assert hasattr(torch.ops.trtllm, "chain_speculative_sampling")
    pytest.importorskip("flashinfer.sampling")


def _probs(logits, top_p=0.95):
    """softmax then FlashInfer's top-p renorm, as the sampler feeds the rejection step."""
    import flashinfer.sampling

    v = logits.shape[-1]
    p = torch.softmax(logits, -1)
    renormed = flashinfer.sampling.top_p_renorm_probs(p.view(-1, v).contiguous(), top_p)
    return renormed.view(logits.shape).contiguous()


def _make(case, batch, k, v, seed):
    """The microbench generators."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rl(shape, scale=3.0):
        return torch.randn(*shape, v, generator=g, device="cuda") * scale

    dl = rl((batch, k))
    if case == "realistic":  # independent draft / target
        tl = torch.cat([dl, rl((batch, 1))], 1) + rl((batch, k + 1), 1.0)
    elif case == "same":  # target == draft: all-accept and zero-residual paths
        tl = torch.cat([dl, rl((batch, 1))], 1)
    elif case == "far":  # target peaked elsewhere: early reject
        tl = rl((batch, k + 1))
        tl[:, :, :8] += 20
    elif case == "ties":
        dl = torch.round(dl * 2) / 2
        tl = torch.round(torch.cat([dl, rl((batch, 1))], 1) * 2) / 2
    elif case == "onehot":
        tl = torch.full((batch, k + 1, v), -1e4, device="cuda")
        tl[:, :, 1234] = 0
    else:
        raise ValueError(case)
    dp, tp = _probs(dl), _probs(tl)
    ids = torch.multinomial(dp.view(-1, v), 1, generator=g).view(batch, k).to(torch.int32)
    seeds = torch.randint(0, 2**31, (batch,), generator=g, device="cuda", dtype=torch.int64)
    offsets = torch.randint(0, 2**20, (batch,), generator=g, device="cuda", dtype=torch.int64)
    return dp, ids.contiguous(), tp, seeds, offsets


# Each draft token's acceptance compares one fp32 product of its Philox draw and the draft probability with the target
# probability (``u * p_draft < p_target``, the stock formula, which the op runs unchanged on the same draws): a
# correctly rounded IEEE product of the same operands, so every implementation of that formula decides the same way.
# The counts and the accepted draft ids (copies of the inputs) are therefore exact. The token drawn after the last
# acceptance is located by inverse CDF: the draw times the residual (or target) mass, against fp32 prefix sums of the
# row. Those sums depend on order: for a 200064-wide row (1024 chains of <= 196 terms, a 1024-leaf tree, a <= 49-tile
# prefix and a 4096-wide in-tile scan) each is within (196 + 10 + 49 + 16) * 2**-24 < 2**-15 of the mass. So two
# implementations can pick the tokens on either side of a CDF boundary when the scaled draw lands within 2**-14 of the
# mass of it. The draws are not visible to the test, so it allows exactly that: a differing drawn token must be the
# reference's CDF neighbour (the mass strictly between them under 2**-14 of the row's, both with mass), for at most
# one (draw, request) per test. A boundary draw has probability ~2**-14 per request; a kernel off by one token would
# differ on nearly every request, and a wrong residual or prefix picks tokens far apart in the CDF.
_CDF_REL = 2**-14


def _resampled(dp, tp, b, pos):
    """fp64 mass request ``b`` draws its last token from after accepting ``pos`` drafts: max(0, target - draft) at the
    rejected position, or the target row when every draft was accepted or the residual has no mass (the stock rule)."""
    t = tp[b, pos].double()
    if pos >= dp.shape[1]:
        return t
    r = (t - dp[b, pos].double()).clamp_min(0)
    return r if bool((r > 0).any()) else t


def _check(got, ref, args, what, boundary, draw):
    """``got`` against the stock op's ``ref`` (see _CDF_REL); ``boundary`` collects the (draw, request) pairs whose
    drawn token sat on a CDF boundary in this test (at most one)."""
    tokens, counts = got
    rtokens, rcounts = ref
    # Tolerance: exact; the counts follow from the IEEE-exact acceptance tests (see above).
    assert torch.equal(counts, rcounts), f"{what}: token counts differ"
    differ = tokens != rtokens
    for b in differ.any(1).nonzero().flatten().tolist():
        last = int(rcounts[b]) - 1
        where = differ[b].nonzero().flatten().tolist()
        assert where == [last], (
            f"{what}: request {b} differs at {where}, not only at the drawn token {last}"
        )
        mass = _resampled(args[0], args[2], b, last)
        lo, hi = sorted((int(tokens[b, last]), int(rtokens[b, last])))
        between = float(mass[lo + 1 : hi].sum())
        assert mass[lo] > 0 and mass[hi] > 0 and between <= _CDF_REL * float(mass.sum()), (
            f"{what}: request {b} drew {int(tokens[b, last])}, the reference {int(rtokens[b, last])}: not CDF "
            f"neighbours (mass between {between:.3e})"
        )
        boundary.add((draw, b))
        assert len(boundary) <= 1, f"{what}: more than one drawn token differs ({sorted(boundary)})"


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:40] for c in op.CELLS])
def test_certified_cells(cell, case) -> None:
    """At each certified (batch, K, vocab): the override, and the explicit entry call at ctas_per_row 1 / 4 / 8 / 16 /
    32 / 64, against the stock op (see _check)."""
    _gpu()
    batch, k, v = cell.spec["batch"], cell.spec["k"], cell.spec["v"]
    boundary = set()
    for seed in range(4):
        args = _make(case, batch, k, v, 1000 * seed + batch)
        ref = op.reference(*args)
        got = entry.chain_spec_mc(*args)
        assert got is not None, "an in-contract input must be served"
        _check(got, ref, args, f"{case} batch={batch} seed={seed}", boundary, seed)
        for ctas in (1, 4, 8, 16, 32, 64):
            if ctas > 1 and batch * ctas > entry.sm_count(args[0].device):
                continue
            got = op(*args, workspace=entry.prebuild(args[0].device), ctas_per_row=ctas)
            _check(
                got,
                ref,
                args,
                f"{case} batch={batch} seed={seed} ctas_per_row={ctas}",
                boundary,
                seed,
            )


def test_outside_the_contract_the_override_declines() -> None:
    """Non-fp32 probs, non-int32 draft tokens, non-int64 or mis-sized seed / offset, a vocab not divisible by 4, a
    misaligned or non-contiguous probs, mismatched shapes, CPU inputs or more requests than MAX_BATCH return None (the
    sampler runs the stock op)."""
    _gpu()
    dp, ids, tp, seeds, offsets = _make("realistic", 2, 3, 32768, 1)
    assert entry.chain_spec_mc(dp, ids, tp, seeds, offsets) is not None
    assert entry.chain_spec_mc(dp.double(), ids, tp, seeds, offsets) is None
    assert entry.chain_spec_mc(dp, ids, tp.half(), seeds, offsets) is None
    assert entry.chain_spec_mc(dp, ids.long(), tp, seeds, offsets) is None
    assert entry.chain_spec_mc(dp, ids, tp, seeds.int(), offsets) is None
    assert entry.chain_spec_mc(dp, ids, tp, seeds[:1], offsets) is None
    assert entry.chain_spec_mc(dp, ids, tp, seeds, offsets[:1]) is None
    assert entry.chain_spec_mc(dp, ids[:, :2].contiguous(), tp, seeds, offsets) is None
    assert entry.chain_spec_mc(dp, ids, tp[:, :3].contiguous(), seeds, offsets) is None
    assert entry.chain_spec_mc(dp[..., :-4], ids, tp[..., :-4], seeds, offsets) is None
    assert (
        entry.chain_spec_mc(
            dp[..., :-2].contiguous(), ids, tp[..., :-2].contiguous(), seeds, offsets
        )
        is None
    )
    flat = torch.empty(dp.numel() + 1, device="cuda")
    assert entry.chain_spec_mc(flat[1:].view(dp.shape), ids, tp, seeds, offsets) is None
    assert entry.chain_spec_mc(dp.cpu(), ids.cpu(), tp.cpu(), seeds.cpu(), offsets.cpu()) is None
    b = entry.MAX_BATCH + 1
    wide = _make("realistic", b, 1, 32768, 2)
    assert entry.chain_spec_mc(*wide) is None
    # More draft tokens than the kernel's shared acceptance probabilities hold.
    deep = _make("realistic", 1, entry.MAX_DRAFT + 1, 32768, 3)
    assert entry.chain_spec_mc(*deep) is None
    edge = _make("realistic", 1, entry.MAX_DRAFT, 32768, 4)
    _check(entry.chain_spec_mc(*edge), op.reference(*edge), edge, "k = MAX_DRAFT", set(), 0)


def _slot_case(case, batch, k, v, seed, slots=16, max_draft=8, v_pad=64):
    """A spec-metadata-like slot buffer [slots, max_draft, v + v_pad] with the request rows' draft probs at random
    distinct slots (the other cells hold junk), plus the gathered contiguous copy the sampler would pass."""
    dp, ids, tp, seeds, offs = _make(case, batch, k, v, seed)
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    buf = torch.rand(slots, max_draft, v + v_pad, generator=g, device="cuda")
    slot_ids = (
        torch.randperm(slots, generator=g, device="cuda")[:batch].to(torch.int64).contiguous()
    )
    buf[slot_ids, :k, :v] = dp
    gathered = buf[slot_ids, :k, :v].contiguous()
    assert torch.equal(gathered, dp)
    return buf, slot_ids, gathered, ids, tp, seeds, offs


def _slots_gpu():
    _gpu()
    assert entry.chain_spec_mc_slots_op() is not None, (
        "this build has no minimax_m31_chain_speculative_sampling_mc_slots"
    )


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("batch", [1, 2, 8])
def test_slots_match_the_stock_op(case, batch) -> None:
    """REJ_SLOTS: reading the draft rows in place by slot (padded draft length and vocab stride, junk in the other
    cells) gives the stock op's result on the gathered rows (see _check)."""
    _slots_gpu()
    k, v = 7, 200064
    boundary = set()
    for seed in range(3):
        buf, slot_ids, gathered, ids, tp, seeds, offs = _slot_case(
            case, batch, k, v, 100 * seed + batch
        )
        got = entry.chain_spec_mc_slots(buf, slot_ids, k, ids, tp, seeds, offs)
        assert got is not None, "an in-contract slot call must be served"
        args = (gathered, ids, tp, seeds, offs)
        _check(got, op.reference(*args), args, f"{case} batch={batch} seed={seed}", boundary, seed)
