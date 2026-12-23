# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's four-launch block verification (`ops/m31_block_verify_fast`, which the sm_103 TP4 and TP8 ModelCores
install) against the stock `block_verification.block_verify`, on one sm_103 GPU.

It gives the stock accepted tokens and counts, computes the stock look-ahead masses and hands the emitted-token sampler
the stock weights, bit for bit: the per-slot draft store read in place and gathered rows; a vocabulary of one chunk,
one across a chunk boundary and the model's; 1, 2, 3, 11, 16 and 24 requests at the model's vocabulary and draft
length; drafts that are not distributions (a NaN row, an entry above 1), a zero row, a drafted token with no draft
mass, and a draft that equals the target.

With fixed proposals (`prob_lens`: the sampler's `draft_prob_lens`), reading the store in place, it gives what the
stock path gives on the gathered rows with those positions one-hot (`interface._fixed_proposals`), without reading
the stored rows there (they hold NaN here): no, some and every position fixed, a CUDA-graph padding row (length 0),
and a drafted token outside the vocabulary at a fixed position. A CUDA graph captured with fixed proposals, its
look-ahead sums side by side on the private streams `install` makes (`ops/m31_look_ahead_sums`), replays the stock
tokens, counts, emitted-row weights and look-ahead masses for other operands and lengths, at 1 to 24 requests.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import m31_block_verify_fast as fast
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.m31_look_ahead_sums import (
    prepare_look_ahead_sums,
)
from tensorrt_llm._torch.speculative import block_verification as stock_bv
from tensorrt_llm._torch.speculative.interface import _fixed_proposals

__extra_import_path__ = [".."]
from _m3_test_inputs import stock_look_ahead_masses  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the kernels run on sm_103",
)

_EDGES = ("none", "nan_row", "zero_row", "zero_token", "above_one", "exact")


@pytest.fixture(scope="module", autouse=True)
def family_library():
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

    try:
        if not hasattr(family_ops(), "minimax_m31_block_residual"):
            pytest.skip("this build has no family block verification")
    except NoTarget as exc:
        pytest.skip(str(exc))


def _recording_sampler(seed, offset, seen):
    def sample(weights):
        seen.append(weights.clone())
        uniforms = stock_bv.counter_uniforms(seed + 7, offset, 1)[:, 0]
        return stock_bv.sample_from_weights(weights, uniforms)

    return sample


def _operands(g, batch, num_drafts, vocab, temperature, edge):
    logits = torch.randn(batch, num_drafts + 1, vocab, device="cuda", generator=g) * 3
    target = torch.softmax(logits / temperature, -1).contiguous()
    draft = torch.softmax(
        logits[:, :num_drafts]
        + torch.randn(batch, num_drafts, vocab, device="cuda", generator=g) * 0.5,
        -1,
    )
    tokens = torch.multinomial(draft.reshape(-1, vocab), 1, generator=g).reshape(batch, num_drafts)
    tokens = tokens.to(torch.int32)
    r, j = batch - 1, num_drafts - 1
    if edge == "nan_row":
        draft[r, j] = float("nan")
    elif edge == "zero_row":
        draft[r, j] = 0.0
    elif edge == "zero_token":
        draft[r, j, tokens[r, j].long()] = 0.0
    elif edge == "above_one":
        draft[r, j] = 2.0
    elif edge == "exact":
        draft[r] = target[r, :num_drafts]
    seed = torch.randint(0, 2**62, (batch,), device="cuda", generator=g)
    offset = torch.randint(0, 2**40, (batch,), device="cuda", generator=g)
    return target, draft, tokens, seed, offset


def _store(g, draft, in_place):
    """The draft rows as the override receives them: (rows, slot ids, the stock path's gathered rows)."""
    batch, num_drafts, vocab = draft.shape
    if not in_place:
        return draft.contiguous(), None, draft.contiguous()
    slots = batch + 3
    store = torch.rand(slots, num_drafts + 2, vocab + 64, device="cuda", generator=g)
    slot_ids = torch.randperm(slots, device="cuda", generator=g)[:batch].contiguous()
    store[slot_ids, :num_drafts, :vocab] = draft
    return store, slot_ids, store[slot_ids, :num_drafts, :vocab]


class _MassRecorder:
    """The family ops namespace as `verify` sees it, keeping a copy of each look-ahead mass tensor `verify` hands the
    emit kernel (the argument its schema names `mass`)."""

    def __init__(self, ops):
        self._ops = ops
        self.masses = []

    def __getattr__(self, name):
        op = getattr(self._ops, name)
        if name != "minimax_m31_block_emit":
            return op
        at = [a.name for a in op.default._schema.arguments].index("mass")

        def emit(*args):
            self.masses.append(args[at].clone())
            return op(*args)

        return emit


@pytest.fixture
def masses(monkeypatch):
    """The look-ahead masses `verify` computes, one [K - 1, B] tensor per call, in call order."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

    recorder = _MassRecorder(family_ops())
    monkeypatch.setattr(fast, "family_ops", lambda: recorder)
    return recorder.masses


@pytest.mark.parametrize(
    "vocab, batch, num_drafts, edge, in_place",
    [(8196, 5, 7, edge, True) for edge in _EDGES]
    + [(8196, 5, 7, edge, False) for edge in ("none", "nan_row")]
    + [(4096, 3, 1, "none", True), (4096, 3, 1, "none", False)]
    + [(200064, b, 7, "none", True) for b in (1, 2, 3, 11, 16, 24)]
    + [(200064, b, 7, "none", False) for b in (1, 2)],
)
def test_block_verify_matches_stock(vocab, batch, num_drafts, edge, in_place, masses):
    g = torch.Generator(device="cuda")
    g.manual_seed(vocab * 31 + batch * 7 + num_drafts)
    for temperature in (0.3, 1.0, 3.0):
        target, draft, tokens, seed, offset = _operands(
            g, batch, num_drafts, vocab, temperature, edge
        )
        rows, ids, gathered = _store(g, draft, in_place)
        seen_stock, seen = [], []
        expected = stock_bv.block_verify(
            tokens,
            gathered,
            target,
            stock_bv.counter_uniforms(seed, offset, num_drafts),
            sample_emitted=_recording_sampler(seed, offset, seen_stock),
        )
        got = fast.block_verify_override(
            rows, ids, tokens, target, seed, offset, _recording_sampler(seed, offset, seen)
        )
        assert got is not None
        assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1])
        assert torch.equal(seen[0].view(torch.int32), seen_stock[0].view(torch.int32))
        # The masses feed the thresholds h: a mismatch that happens not to flip a token here is still caught.
        want_masses = stock_look_ahead_masses(tokens, gathered, target)
        assert torch.equal(masses[-1].view(torch.int32), want_masses.view(torch.int32))


def test_block_verify_declines_outside_its_contract():
    target = torch.full((1, 8, 4098), 1 / 4098, device="cuda")
    draft = torch.full((1, 7, 4098), 1 / 4098, device="cuda")
    tokens = torch.zeros(1, 7, dtype=torch.int32, device="cuda")
    seed = torch.zeros(1, dtype=torch.int64, device="cuda")

    def never(weights):
        raise AssertionError("a declined call draws nothing")

    # A vocabulary that is not a multiple of 4, then int64 drafted tokens.
    assert fast.block_verify_override(draft, None, tokens, target, seed, seed, never) is None
    target, draft = target[..., :4096].contiguous(), draft[..., :4096].contiguous()
    assert fast.block_verify_override(draft, None, tokens.long(), target, seed, seed, never) is None


def _fixed_case(g, batch, num_drafts, vocab, lens):
    target, draft, tokens, seed, offset = _operands(g, batch, num_drafts, vocab, 1.0, "none")
    store, slot_ids, _ = _store(g, draft, True)
    prob_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    for r, n in enumerate(lens):
        # The stored rows of fixed positions are never read.
        store[slot_ids[r], n:num_drafts] = float("nan")
    return target, tokens, seed, offset, store, slot_ids, prob_lens


def _stock_with_fixed(target, tokens, seed, offset, store, slot_ids, prob_lens):
    num_drafts, vocab = tokens.shape[1], target.shape[-1]
    rows = _fixed_proposals(store[slot_ids, :num_drafts, :vocab], tokens, prob_lens)
    seen = []
    out = stock_bv.block_verify(
        tokens,
        rows,
        target,
        stock_bv.counter_uniforms(seed, offset, num_drafts),
        sample_emitted=_recording_sampler(seed, offset, seen),
    )
    return out, seen[0], stock_look_ahead_masses(tokens, rows, target)


@pytest.mark.parametrize(
    "vocab, lens",
    [
        (8196, [7, 7, 7]),
        (8196, [0, 3, 7]),
        (8196, [1, 6, 2]),
        (8196, [0, 0, 0]),
        (200064, [7]),
        (200064, [4]),
        (200064, [7, 0]),
        (200064, [2, 5]),
    ],
)
def test_fixed_proposals_read_in_place_match_the_stock_one_hot(vocab, lens, masses):
    g = torch.Generator(device="cuda")
    g.manual_seed(vocab + 17 * sum(lens) + len(lens))
    num_drafts = 7
    target, tokens, seed, offset, store, slot_ids, prob_lens = _fixed_case(
        g, len(lens), num_drafts, vocab, lens
    )
    if lens[0] < num_drafts:
        # A drafted token outside the vocabulary at a fixed position: an all-zero proposal row.
        tokens[0, num_drafts - 1] = vocab + 5
    (want_tokens, want_counts), want_weights, want_masses = _stock_with_fixed(
        target, tokens, seed, offset, store, slot_ids, prob_lens
    )
    seen = []
    got = fast.block_verify_override(
        store,
        slot_ids,
        tokens,
        target,
        seed,
        offset,
        _recording_sampler(seed, offset, seen),
        prob_lens=prob_lens,
    )
    assert got is not None
    assert torch.equal(got[0], want_tokens) and torch.equal(got[1], want_counts)
    assert torch.equal(seen[0].view(torch.int32), want_weights.view(torch.int32))
    assert torch.equal(masses[-1].view(torch.int32), want_masses.view(torch.int32))


@pytest.mark.parametrize("batch", [1, 2, 3, 11, 16, 24])
def test_fixed_proposals_replay_in_a_cuda_graph(batch, masses):
    """Captured with fixed proposals and the look-ahead sums side by side on private streams, the graph's replays
    follow the operands, lengths and tokens written into its inputs (and never read the stored rows of the positions
    they fix): the stock tokens, counts, emitted-row weights and look-ahead masses, bit for bit."""
    g = torch.Generator(device="cuda")
    g.manual_seed(5 + batch)
    num_drafts, vocab = 7, 200064
    prepare_look_ahead_sums(torch.cuda.current_device(), num_drafts - 1)
    inputs = _fixed_case(g, batch, num_drafts, vocab, [num_drafts] * batch)
    target, tokens, seed, offset, store, slot_ids, prob_lens = inputs
    seen = []
    sample = _recording_sampler(seed, offset, seen)

    fast.block_verify_override(
        store, slot_ids, tokens, target, seed, offset, sample, prob_lens=prob_lens
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fast.block_verify_override(
            store, slot_ids, tokens, target, seed, offset, sample, prob_lens=prob_lens
        )
    assert out is not None
    weights, mass = seen[-1], masses[-1]
    for lens in (
        [num_drafts] * batch,
        [(3 * r) % (num_drafts + 1) for r in range(batch)],
        [(5 + 3 * r) % (num_drafts + 1) for r in range(batch)],
    ):
        for dst, src in zip(inputs, _fixed_case(g, batch, num_drafts, vocab, lens)):
            dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
        (want_tokens, want_counts), want_weights, want_masses = _stock_with_fixed(*inputs)
        assert torch.equal(out[0], want_tokens) and torch.equal(out[1], want_counts), lens
        assert torch.equal(weights.view(torch.int32), want_weights.view(torch.int32)), lens
        assert torch.equal(mass.view(torch.int32), want_masses.view(torch.int32)), lens


def test_fixed_proposals_outside_the_contract_decline():
    target = torch.full((2, 8, 4096), 1 / 4096, device="cuda")
    draft = torch.full((2, 7, 4096), 1 / 4096, device="cuda")
    tokens = torch.zeros(2, 7, dtype=torch.int32, device="cuda")
    seed = torch.zeros(2, dtype=torch.int64, device="cuda")

    def never(weights):
        raise AssertionError("a declined call draws nothing")

    for prob_lens in (
        torch.zeros(2, dtype=torch.int64, device="cuda"),
        torch.zeros(3, dtype=torch.int32, device="cuda"),
        torch.zeros(4, dtype=torch.int32, device="cuda")[::2],
    ):
        assert (
            fast.block_verify_override(
                draft, None, tokens, target, seed, seed, never, prob_lens=prob_lens
            )
            is None
        )
