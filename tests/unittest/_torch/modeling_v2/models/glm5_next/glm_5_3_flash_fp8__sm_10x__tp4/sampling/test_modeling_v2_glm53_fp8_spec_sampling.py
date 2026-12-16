# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the glm5_next fp8 tp4 sampling entries: the draft sampler, the slot-indexed rejection acceptance and
the in-place padding-row fill (``ops/sampling``).

The rejection acceptance is gated against the stock ``trtllm::chain_speculative_sampling`` on the same operands (its
acceptance decisions bitwise). The draft sampler draws, so its proposal is gated against the softmax and its tokens
against the inverse CDF of the same uniforms and by their distribution; the end-to-end check runs both ops as the
worker does and tests that the emitted tokens follow the target distribution.
"""

import math

import pytest
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.sampling import (  # noqa: E501
    philox as philox_ops,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.sampling.chain_accept import (  # noqa: E501
    chain_accept,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.sampling.draft_sample import (  # noqa: E501
    draft_sample,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.sampling.padding_rows import (  # noqa: E501
    zero_padding_rows,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="the glm5_next fp8 tp4 entries are certified on sm_100 and sm_103",
)

DEV = "cuda"
#: Slot rows of the draft-probability buffers the tests build (the last is the padding row).
SLOTS = 80
DUMMY = SLOTS


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def _logits(rows: int, vocab: int, seed: int, scale: float = 3.0) -> torch.Tensor:
    """Logits whose softmax spreads over a few hundred entries, like a language model's."""
    g = _gen(seed)
    x = torch.randn(rows, vocab, device=DEV, generator=g) * scale
    return x


def _slots(rows: int, seed: int, padding=()) -> torch.Tensor:
    perm = torch.randperm(SLOTS, generator=torch.Generator().manual_seed(seed))[:rows]
    slots = perm.to(torch.int64).to(DEV)
    for r in padding:
        slots[r] = DUMMY
    return slots


# --------------------------------------------------------------------------------------------------------------------
# Philox
# --------------------------------------------------------------------------------------------------------------------


@triton.jit
def _uniforms_kernel(seeds, offsets, out):
    b = tl.program_id(0)
    u = philox_ops.curand_row_uniforms(tl.load(seeds + b), tl.load(offsets + b))
    tl.store(out + b * 8 + tl.arange(0, 8), u)


def test_curand_row_uniforms_match_the_torch_philox():
    rows = 64
    seeds = torch.randint(0, 2**62, (rows,), device=DEV, generator=_gen(1))
    offsets = torch.randint(0, 2**62, (rows,), device=DEV, generator=_gen(2))
    offsets[0] = 0
    out = torch.empty(rows, 8, device=DEV)
    _uniforms_kernel[(rows,)](seeds, offsets, out)
    ref = philox_ops.curand_row_uniforms_reference(seeds, offsets)
    assert torch.equal(out, ref)
    assert bool(((out > 0) & (out <= 1)).all())


# --------------------------------------------------------------------------------------------------------------------
# Draft sampler
# --------------------------------------------------------------------------------------------------------------------


def _draft_case(spec: dict, seed: int):
    rows, vocab = spec["rows"], spec["vocab"]
    logits = _logits(rows, vocab, seed).to(spec["dtype"])
    temps = torch.rand(rows, device=DEV, generator=_gen(seed + 1)) * 1.5 + 0.25
    for r in spec.get("greedy", ()):
        temps[r] = 0.0
    seeds = torch.randint(0, 2**40, (rows,), device=DEV, generator=_gen(seed + 2))
    offsets = torch.randint(0, 2**40, (rows,), device=DEV, generator=_gen(seed + 3))
    slots = _slots(rows, seed, spec.get("padding", ()))
    steps = 3
    probs = torch.full((SLOTS + 1, steps, vocab + 64), float("nan"), device=DEV)
    return dict(
        logits=logits,
        temperatures=temps,
        seeds=seeds,
        offsets=offsets,
        slot_offset=160,
        slot_ids=slots,
        dummy_row=DUMMY,
        draft_probs=probs,
        step=spec.get("step", 0),
    )


def _draw_distance(tokens: torch.Tensor, args: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """For each row, how far (as a fraction of the row's mass) the FP64 inverse-CDF threshold ``u * S`` lies outside
    the interval of the drawn token (0 where the interval holds it), and the token's FP64 weight."""
    rows, vocab = args["logits"].shape
    temps = args["temperatures"][:rows].float()
    inv_t = 1.0 / torch.where(temps > 0, temps, 1e-6)
    real = args["slot_ids"][:rows] != args["dummy_row"]
    z = torch.where(
        real[:, None], args["logits"].float(), torch.zeros_like(args["logits"], dtype=torch.float32)
    )
    z = (z * inv_t[:, None]).double()
    off = args["offsets"][:rows] + args["slot_offset"]
    zero = torch.zeros_like(off)
    r, _, _, _ = philox_ops.philox4x32_10(
        args["seeds"][:rows], zero, zero + 1, off & 0xFFFFFFFF, off >> 32
    )
    w = torch.exp(z - z.amax(dim=-1, keepdim=True))
    running = torch.cumsum(w, dim=-1)
    total = running[:, -1]
    threshold = (r >> 8).double() * 2.0**-24 * total
    t = tokens.long()[:, None]
    weight = w.gather(1, t)[:, 0]
    high = running.gather(1, t)[:, 0]
    outside = torch.maximum(high - weight - threshold, threshold - high).clamp(min=0)
    return outside / total, weight


@pytest.mark.parametrize("cell", draft_sample.CELLS, ids=[c.why for c in draft_sample.CELLS])
def test_draft_sample_cells(cell):
    args = _draft_case(cell.spec, cell.seed_base() % 1000)
    with validating(draft_sample):
        tokens = draft_sample(**args)
    ref_tokens, ref_q = draft_sample.reference(**args)
    rows, vocab = args["logits"].shape
    stored = args["draft_probs"][args["slot_ids"], args["step"], :vocab]
    padding = set(cell.spec.get("padding", ()))
    greedy = set(cell.spec.get("greedy", ()))
    for r in range(rows):
        if r in greedy:
            assert torch.equal(stored[r], ref_q[r]), f"row {r}: the greedy proposal is not one-hot"
        else:
            torch.testing.assert_close(stored[r], ref_q[r], rtol=2e-5, atol=1e-12)
    if padding:
        assert torch.allclose(stored[sorted(padding)], torch.full_like(stored[0], 1.0 / vocab))
    # The rest of the buffer is untouched.
    untouched = torch.ones(args["draft_probs"].shape, dtype=torch.bool, device=DEV)
    untouched[args["slot_ids"], args["step"], :vocab] = False
    assert bool(args["draft_probs"][untouched].isnan().all())
    # Greedy rows take the argmax; a sampled row's token is the one whose interval of the running sum holds u * S,
    # up to the FP32 rounding of the kernel's sums (where it can take a neighbour of the FP64 reference's token).
    sampled = torch.tensor([r not in greedy for r in range(rows)], device=DEV)
    assert torch.equal(tokens.long()[~sampled], ref_tokens[~sampled])
    distance, weight = _draw_distance(tokens, args)
    assert bool((weight[sampled] > 0).all())
    assert float(distance[sampled].max()) <= 1e-5, distance
    assert int((tokens.long() != ref_tokens).sum()) <= 1, (tokens, ref_tokens)
    again = draft_sample(**args)
    assert torch.equal(again, tokens)


def test_draft_sample_proposal_matches_the_stock_sampler():
    """Unfiltered rows: the proposal the stock fused sampler stores, within FP32 rounding."""
    from tensorrt_llm._torch.pyexecutor.sampler.ops import custom

    rows, vocab = 6, 154880
    args = _draft_case(dict(rows=rows, vocab=vocab, dtype=torch.bfloat16), 7)
    args["slot_ids"] = torch.arange(rows, dtype=torch.int64, device=DEV)
    draft_sample(**args)
    temps = args["temperatures"]
    _, probs = custom.fused_sample_from_logits_with_probs(
        args["logits"],
        temps,
        torch.full((rows,), 2**31 - 1, dtype=torch.int32, device=DEV),
        torch.ones(rows, device=DEV),
        torch.zeros(rows, device=DEV),
        seed=args["seeds"][:rows],
        offset=args["offsets"][:rows],
        greedy_threshold=1e-4,
    )
    torch.testing.assert_close(args["draft_probs"][:rows, 0, :vocab], probs, rtol=2e-5, atol=1e-12)


def test_draft_sample_tokens_follow_the_proposal():
    """Many rows with the same logits and their own offsets are independent draws from one proposal."""
    rows, vocab, support = 4096, 154880, 48
    g = _gen(5)
    base = torch.full((vocab,), -30.0, device=DEV)
    support_ids = torch.randperm(vocab, generator=torch.Generator().manual_seed(5))[:support].to(
        DEV
    )
    base[support_ids] = torch.randn(support, device=DEV, generator=g)
    logits = base.expand(rows, vocab).contiguous()
    counts = torch.zeros(vocab, dtype=torch.float64, device=DEV)
    draws = 0
    for launch in range(6):
        probs = torch.empty((rows + 1, 1, vocab), device=DEV)
        tokens = draft_sample(
            logits,
            torch.ones(rows, device=DEV),
            torch.full((rows,), 12345, dtype=torch.int64, device=DEV),
            torch.arange(rows, dtype=torch.int64, device=DEV) * 1024 + launch,
            0,
            torch.arange(rows, dtype=torch.int64, device=DEV),
            rows,
            probs,
            0,
        )
        counts += torch.bincount(tokens.long(), minlength=vocab).double()
        draws += rows
    q = torch.softmax(base.double(), dim=0)
    expected = q * draws
    keep = expected > 5
    stat = float((((counts - expected) ** 2) / expected)[keep].sum())
    dof = int(keep.sum()) - 1
    # 1e-4 upper tail of chi-square(dof) by Wilson-Hilferty.
    z = 3.719
    limit = dof * (1 - 2 / (9 * dof) + z * math.sqrt(2 / (9 * dof))) ** 3
    assert stat < limit, (stat, limit, dof)
    rare = float(expected[~keep].sum())
    assert float(counts[~keep].sum()) <= rare + 5 + 4 * math.sqrt(rare + 1)


# --------------------------------------------------------------------------------------------------------------------
# Rejection acceptance
# --------------------------------------------------------------------------------------------------------------------


def _accept_case(spec: dict, seed: int):
    batch, d, vocab = spec["batch"], spec["num_draft"], spec["vocab"]
    g = _gen(seed)
    # Correlated target and draft distributions, so every draft position is accepted sometimes.
    shared = torch.randn(batch, d + 1, vocab, device=DEV, generator=g) * 3
    target = torch.softmax(
        shared + 0.7 * torch.randn(shared.shape, device=DEV, generator=g), dim=-1
    )
    draft_rows = torch.softmax(
        shared[:, :d] + 0.7 * torch.randn(batch, d, vocab, device=DEV, generator=g), -1
    )
    tokens = torch.multinomial(draft_rows.reshape(-1, vocab), 1, generator=g).view(batch, d).int()
    slots = _slots(batch, seed)
    buf = torch.full((SLOTS + 1, 4 if d <= 4 else d, vocab + 32), float("nan"), device=DEV)
    buf[slots, :d, :vocab] = draft_rows
    seeds = torch.randint(0, 2**40, (batch,), device=DEV, generator=g)
    offsets = torch.randint(0, 2**40, (batch,), device=DEV, generator=g)
    return dict(
        draft_buf=buf,
        slot_ids=slots,
        num_draft=d,
        draft_token_ids=tokens.contiguous(),
        target_probs=target.contiguous(),
        seed=seeds,
        offset=offsets,
    )


def _stock(args):
    d = args["num_draft"]
    vocab = args["target_probs"].shape[2]
    gathered = args["draft_buf"][args["slot_ids"], :d, :vocab].contiguous()
    return torch.ops.trtllm.chain_speculative_sampling(
        gathered, args["draft_token_ids"], args["target_probs"], args["seed"], args["offset"]
    )


@pytest.mark.parametrize("cell", chain_accept.CELLS, ids=[c.why for c in chain_accept.CELLS])
def test_chain_accept_matches_the_stock_kernel(cell):
    mismatched = 0
    total = 0
    for trial in range(4):
        args = _accept_case(cell.spec, cell.seed_base() % 1000 + trial)
        with validating(chain_accept):
            tokens, counts = chain_accept(**args)
        stock_tokens, stock_counts = _stock(args)
        assert torch.equal(counts, stock_counts), "the acceptance decisions differ"
        d = args["num_draft"]
        positions = torch.arange(d + 1, device=DEV)[None, :]
        accepted = positions < (counts[:, None] - 1)
        assert torch.equal(tokens[accepted], stock_tokens[accepted])
        assert bool((tokens[positions >= counts[:, None]] == -1).all())
        drawn = tokens.gather(1, (counts - 1).long()[:, None])
        stock_drawn = stock_tokens.gather(1, (counts - 1).long()[:, None])
        mismatched += int((drawn != stock_drawn).sum())
        total += counts.numel()
    # The inverse CDF adds the same tiles in another association: a token differs only where the threshold falls
    # within rounding of a running sum.
    assert mismatched <= max(1, total // 500), (mismatched, total)


def test_chain_accept_matches_its_reference_on_a_small_vocabulary():
    args = _accept_case(dict(batch=12, num_draft=3, vocab=9000), 21)
    tokens, counts = chain_accept(**args)
    ref_tokens, ref_counts = chain_accept.reference(**args)
    assert torch.equal(counts, ref_counts)
    assert torch.equal(tokens, ref_tokens)


def test_chain_accept_residual_without_mass_draws_the_target():
    """Where the target weights are half the draft probabilities, every rejection finds no residual mass and draws
    from the target weights."""
    args = _accept_case(dict(batch=64, num_draft=3, vocab=20000), 33)
    d, vocab = args["num_draft"], args["target_probs"].shape[2]
    args["target_probs"][:, :d] = 0.5 * args["draft_buf"][args["slot_ids"], :d, :vocab]
    tokens, counts = chain_accept(**args)
    stock_tokens, stock_counts = _stock(args)
    assert bool((counts <= d).any()), "no request rejected a draft"
    assert torch.equal(counts, stock_counts)
    assert torch.equal(tokens, stock_tokens)


def test_draft_sampler_and_acceptance_emit_the_target_distribution():
    """The worker's loop for one draft: sample the draft token from q with the draft sampler, accept or reject it
    against p. The emitted first token follows p whatever q is."""
    rows, vocab, support = 8192, 154880, 24
    g = _gen(9)
    ids = torch.randperm(vocab, generator=torch.Generator().manual_seed(9))[:support].to(DEV)
    draft_logits = torch.full((vocab,), -40.0, device=DEV)
    draft_logits[ids] = torch.randn(support, device=DEV, generator=g) * 1.5
    target_logits = torch.full((vocab,), -40.0, device=DEV)
    target_logits[ids] = torch.randn(support, device=DEV, generator=g) * 1.5
    p = torch.softmax(target_logits, dim=0)
    counts = torch.zeros(vocab, dtype=torch.float64, device=DEV)
    draws = 0
    for launch in range(4):
        buf = torch.empty((rows + 1, 1, vocab), device=DEV)
        slots = torch.arange(rows, dtype=torch.int64, device=DEV)
        offsets = torch.arange(rows, dtype=torch.int64, device=DEV) * 4096 + launch * 64
        seeds = torch.full((rows,), 99, dtype=torch.int64, device=DEV)
        drafts = draft_sample(
            draft_logits.expand(rows, vocab).contiguous(),
            torch.ones(rows, device=DEV),
            seeds,
            offsets,
            32,
            slots,
            rows,
            buf,
            0,
        )
        target = torch.stack([p, p]).expand(rows, 2, vocab).contiguous()
        tokens, _ = chain_accept(
            buf, slots, 1, drafts.view(rows, 1).contiguous(), target, seeds, offsets
        )
        counts += torch.bincount(tokens[:, 0].long(), minlength=vocab).double()
        draws += rows
    expected = p.double() * draws
    keep = expected > 5
    stat = float((((counts - expected) ** 2) / expected)[keep].sum())
    dof = int(keep.sum()) - 1
    limit = dof * (1 - 2 / (9 * dof) + 3.719 * math.sqrt(2 / (9 * dof))) ** 3
    assert stat < limit, (stat, limit, dof)


# --------------------------------------------------------------------------------------------------------------------
# Padding rows
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cell", zero_padding_rows.CELLS, ids=[c.why for c in zero_padding_rows.CELLS]
)
def test_zero_padding_rows_cells(cell):
    spec = cell.spec
    first = spec.get("first", 0)
    rows = spec["requests"] * spec["rows_per_request"]
    logits = _logits(rows, spec["vocab"], 3).to(spec["dtype"])
    slots = _slots(first + spec["requests"], 4)
    for r in spec["padding"]:
        slots[first + r] = DUMMY
    ref = zero_padding_rows.reference(logits, slots, first, spec["rows_per_request"], DUMMY)
    with validating(zero_padding_rows):
        out = zero_padding_rows(logits, slots, first, spec["rows_per_request"], DUMMY)
    assert out is logits
    assert torch.equal(out, ref)


# --------------------------------------------------------------------------------------------------------------------
# CUDA graphs
# --------------------------------------------------------------------------------------------------------------------


def test_the_ops_replay_from_a_cuda_graph():
    """The decode step's sequence (draft sampling, padding fill, acceptance) captured once and replayed on new
    inputs computes what the eager calls compute."""
    spec = dict(rows=8, vocab=154880, dtype=torch.bfloat16, step=1)
    args = _draft_case(spec, 40)
    acc = _accept_case(dict(batch=8, num_draft=3, vocab=154880), 41)
    logits_in = args["logits"].clone()
    target_in = acc["target_probs"].clone()

    def body():
        tokens = draft_sample(**dict(args, logits=logits_in))
        accepted = chain_accept(**dict(acc, target_probs=target_in))
        return tokens, accepted

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        body()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = body()
    for seed in (50, 51):
        new = _draft_case(spec, seed)
        logits_in.copy_(new["logits"])
        new_acc = _accept_case(dict(batch=8, num_draft=3, vocab=154880), seed)
        target_in.copy_(new_acc["target_probs"])
        graph.replay()
        torch.cuda.synchronize()
        eager_tokens = draft_sample(**dict(args, logits=new["logits"]))
        eager = chain_accept(**dict(acc, target_probs=new_acc["target_probs"]))
        assert torch.equal(outs[0], eager_tokens)
        assert torch.equal(outs[1][0], eager[0]) and torch.equal(outs[1][1], eager[1])
