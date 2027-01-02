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
"""The TP8 vocabulary-sharded verify and draft chain against the replicated one: eight ranks on one
GPU, each on its own stream and receive buffer."""

from types import SimpleNamespace

import pytest
import torch

VOCAB = 262144
RANKS = 8
SHARD = VOCAB // RANKS
SLOTS = 11
DUMMY = SLOTS - 1

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="SM103 kernels",
)


def _worker():
    from tensorrt_llm._torch.speculative.interface import SpecWorkerBase

    class Worker:
        _compute_probs_from_logits = staticmethod(SpecWorkerBase._compute_probs_from_logits)
        _sample_from_logits = staticmethod(SpecWorkerBase._sample_from_logits)
        _unfiltered_sampling_params = staticmethod(SpecWorkerBase._unfiltered_sampling_params)

        def _block_emission_sampler(self, metadata, seed, offset):
            return SpecWorkerBase._block_emission_sampler(self, metadata, seed, offset)

    return Worker()


def _edit_tables(device, gen):
    from tensorrt_llm._torch.speculative import logit_edits as E

    rules, tail, biases = E.MAX_BAD_WORDS, E._TAIL_LEN, E.MAX_BIAS_TOKENS
    counts = (torch.rand((SLOTS, VOCAB), generator=gen, device=device) < 0.002).int()
    penalty = SimpleNamespace(
        dummy_row=DUMMY,
        counts=counts,
        prompt_mask=torch.randint(
            -(2**31),
            2**31 - 1,
            (SLOTS, VOCAB // 32),
            generator=gen,
            device=device,
            dtype=torch.int32,
        )
        & torch.randint(
            0, 2**31 - 1, (SLOTS, VOCAB // 32), generator=gen, device=device, dtype=torch.int32
        ),
        repetition=torch.full((SLOTS,), 1.1, device=device),
        presence=torch.full((SLOTS,), 0.4, device=device),
        frequency=torch.full((SLOTS,), 0.15, device=device),
        active=torch.arange(SLOTS, device=device) % 2 == 1,
    )
    bias_ids = torch.zeros((SLOTS, biases), dtype=torch.int64, device=device)
    bias_values = torch.zeros((SLOTS, biases), device=device)
    bias_ids[:, :64] = torch.randint(0, VOCAB, (SLOTS, 64), generator=gen, device=device)
    bias_values[:, :64] = torch.randn((SLOTS, 64), generator=gen, device=device) * 3
    ban_tokens = torch.zeros((SLOTS, rules), dtype=torch.int64, device=device)
    ban_valid = torch.zeros((SLOTS, rules), dtype=torch.bool, device=device)
    ban_tokens[:, :32] = torch.randint(0, VOCAB, (SLOTS, 32), generator=gen, device=device)
    ban_valid[:, :32] = True
    prefixes = torch.full((SLOTS, rules, tail), E._ANY_TOKEN, dtype=torch.int32, device=device)
    edits = SimpleNamespace(
        vocab_size=VOCAB,
        dummy_row=DUMMY,
        bias_ids=bias_ids,
        bias_values=bias_values,
        ban_prefixes=prefixes,
        ban_tokens=ban_tokens,
        ban_valid=ban_valid,
        tail=torch.full((SLOTS, tail), -2, dtype=torch.int32, device=device),
        shift_rows=(torch.arange(SLOTS, device=device) % 3 == 0).view(SLOTS, 1),
    )
    return penalty, edits


def _metadata(batch, slots, temps, gen, device, penalty, edits):
    from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

    rows = 9 * batch
    per_row = temps.repeat_interleave(9)
    return SimpleNamespace(
        advanced_sampling_mode=AdvancedSamplingMode.FULL,
        batch_slot_ids=slots,
        draft_probs=torch.zeros((SLOTS, 8, VOCAB), device=device),
        draft_prob_lens=torch.full((batch,), 8, dtype=torch.int32, device=device),
        dummy_slot_row=DUMMY,
        draft_probs_last_dim=0,
        penalty_state=penalty,
        logit_edit_state=edits,
        temperatures=per_row,
        top_ks=torch.zeros((rows,), dtype=torch.int32, device=device),
        top_ps=torch.ones((rows,), device=device),
        min_ps=torch.zeros((rows,), device=device),
        request_seeds=torch.randint(0, 2**62, (batch,), generator=gen, device=device),
        request_offsets=torch.randint(0, 2**40, (batch,), generator=gen, device=device),
        rng_draft_slot=lambda step: 3 + step,
    )


def _copy_meta(meta):
    out = SimpleNamespace(**vars(meta))
    out.draft_probs = meta.draft_probs.clone()
    return out


def _plans(device, w1, w2, cap):
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.sharded_chain import (
        ShardedSampling,
        packet_bytes,
    )

    buffers = [
        torch.full((packet_bytes(cap) // 8,), -1, dtype=torch.int64, device=device)
        for _ in range(RANKS)
    ]
    peers = [b.data_ptr() for b in buffers]
    plans = [
        ShardedSampling(r, peers, device, w1, w2, max_rows=cap, pdl=False, keepalive=buffers)
        for r in range(RANKS)
    ]
    return plans


def _warm(plans, metadata, device):
    """Compile and load the non-exchange kernels at one row and at the test's batch before ranks can
    wait on each other: one rank compiling a new specialization would stall the others past the timeout."""
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.filtered_markov import (
        _gather_anchor,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.linear_block_verify import (
        draft_rng_offsets,
        zero_padding_rows_inplace,
    )

    plan = plans[0]
    for rows in sorted({1, metadata.batch_slot_ids.numel()}):
        slots = metadata.batch_slot_ids[:rows]
        zero_padding_rows_inplace(torch.zeros((8 * rows, SHARD), device=device), slots, DUMMY, 8)
        draft_rng_offsets(metadata.request_offsets, 0, rows, 8, 3, 32)
        _gather_anchor[(rows,)](slots, plan.w1, plan.anchor[0, :rows], VOCAB, 256, num_warps=1)
    for rows in range(1, 4):
        torch.mm(plan.anchor[0, :rows], plan.w2_shard.t(), out=plan.bias[0, :rows])
    torch.cuda.synchronize()


def _on_ranks(streams, fn):
    """Run every rank's work from its own host thread and stream, as separate processes would."""
    import gc
    import threading

    main = torch.cuda.current_stream()
    out = [None] * len(streams)
    errors = []

    def run(r):
        try:
            with torch.cuda.stream(streams[r]):
                out[r] = fn(r)
            streams[r].synchronize()
        except BaseException as exc:  # surfaced below
            errors.append(exc)

    for stream in streams:
        stream.wait_stream(main)
    threads = [threading.Thread(target=run, args=(r,)) for r in range(len(streams))]
    # A collection in a rank thread could unload a CuTe library, which waits for the spinning peers.
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        if enabled:
            gc.enable()
    if errors:
        raise errors[0]
    torch.cuda.synchronize()
    return out


def _defer_proposals(plans):
    """Hold each rank's proposal launch for ``_draft_on_ranks``."""
    deferred = [None] * len(plans)
    for r, plan in enumerate(plans):
        plan._probs = lambda *args, r=r, launch=plan._probs: deferred.__setitem__(r, (launch, args))
    return deferred


def _draft_on_ranks(streams, deferred, fn):
    """``fn(r)`` drafts on rank ``r``. One GPU runs every rank: the proposal launches, whose CTAs wait
    on all ranks, start once every rank has drawn, so their spinning CTAs never stall a rank's draw."""
    out = _on_ranks(streams, fn)
    _on_ranks(streams, lambda r: deferred[r][0](*deferred[r][1]))
    return out


# One GPU holds every rank's spinning programs at once, which bounds the batch here.
@pytest.mark.parametrize("batch", [1, 2])
def test_sharded_chain_matches_replicated(batch):
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.filtered_markov import (
        FilteredMarkovSampler,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.fused_logit_edits import (
        edit_linear_requests,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.linear_slot_verify import (
        verify_linear_rejection,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(1234 + batch)
    w1 = (torch.randn((VOCAB, 256), generator=gen, device=device) * 0.05).bfloat16()
    w2 = (torch.randn((VOCAB, 256), generator=gen, device=device) * 0.05).bfloat16()
    penalty, edits = _edit_tables(device, gen)
    slots = torch.tensor([3, 6, 1, 9][:batch], dtype=torch.int64, device=device)
    temps = torch.tensor([1.0, 0.7, 0.0, 1.3][:batch], device=device)
    worker = _worker()
    reference = _metadata(batch, slots, temps, gen, device, penalty, edits)
    sampler = FilteredMarkovSampler(device, False, None, 0, max_rows=10)
    plans = _plans(device, w1, w2, cap=4)
    deferred = _defer_proposals(plans)
    metas = [_copy_meta(reference) for _ in range(RANKS)]
    streams = [torch.cuda.Stream(device) for _ in range(RANKS)]
    _warm(plans, reference, device)
    filters = (
        temps,
        torch.full((batch,), 2**31 - 1, dtype=torch.int32, device=device),
        torch.ones((batch,), device=device),
        torch.zeros((batch,), device=device),
    )
    previous = torch.randint(0, VOCAB, (batch,), generator=gen, device=device)
    for step in range(3):
        # Draft: the replicated sampler and every rank's shard. Odd steps make the first position
        # before the draft, as the worker's side stream does.
        draft = torch.randn((batch, 8, VOCAB), generator=gen, device=device) * 3
        expected = sampler.sample(draft.clone(), previous, w1, w2, reference, filters)
        # The deferred proposal launches read the shards: keep them alive until those run.
        shards = [draft[..., r * SHARD : (r + 1) * SHARD].clone() for r in range(RANKS)]
        drawn = _draft_on_ranks(
            streams,
            deferred,
            lambda r: plans[r]
            .draft(
                shards[r],
                previous,
                metas[r],
                temps,
                first=plans[r].first_position(previous) if step % 2 else None,
            )
            .clone(),
        )
        tokens = drawn[0]
        for r in range(RANKS):
            assert torch.equal(drawn[r], tokens), f"step {step} rank {r} draft tokens"
        # The ranks draw by Gumbel-max: their proposals match while their tokens do.
        for row in range(batch):
            slot = int(slots[row])
            for k in range(8):
                if not torch.equal(tokens[row, :k], expected[row, :k]):
                    break
                for r in range(RANKS):
                    cols = slice(r * SHARD, (r + 1) * SHARD)
                    assert torch.equal(
                        metas[r].draft_probs[slot, k, cols], reference.draft_probs[slot, k, cols]
                    ), f"step {step} rank {r} row {row} position {k} proposals"

        # Verify the ranks' drafts against new target logits; the replicated verifier reads every
        # rank's proposal columns.
        for r in range(RANKS):
            cols = slice(r * SHARD, (r + 1) * SHARD)
            reference.draft_probs[slots, :, cols] = metas[r].draft_probs[slots][..., cols]
        target = torch.randn((9 * batch, VOCAB), generator=gen, device=device) * 4
        # Favor each request's drafts up to a random depth so prefixes of every length occur.
        depth = torch.randint(0, 10, (batch,), generator=gen, device=device)
        rows = torch.arange(9 * batch, device=device)
        position = rows % 9
        favored = (position < 8) & (position < depth.repeat_interleave(9))
        drafted = (
            tokens.to(torch.int64)
            .repeat_interleave(9, dim=0)
            .gather(1, position.clamp(max=7).view(-1, 1))
            .view(-1)
        )
        target[rows[favored], drafted[favored]] += 40.0
        seed = torch.randint(0, 2**62, (batch,), generator=gen, device=device)
        offset = torch.randint(0, 2**40, (batch,), generator=gen, device=device)
        edited = edit_linear_requests(target, tokens, slots, penalty, edits)
        want = verify_linear_rejection(
            edited, tokens, reference, seed, offset, pdl=False, worker=worker
        )
        assert want is not None
        got = _on_ranks(
            streams,
            lambda r: tuple(
                t.clone()
                for t in plans[r].verify(
                    target[:, r * SHARD : (r + 1) * SHARD].clone(), tokens, metas[r], seed, offset
                )
            ),
        )
        for r in range(RANKS):
            assert torch.equal(got[r][0], got[0][0]), f"step {step} rank {r} accepted tokens"
            assert torch.equal(got[r][1], want[1]), f"step {step} rank {r} counts"
        # The ranks emit by Gumbel-max: the accepted prefixes match.
        for row in range(batch):
            emitted = int(want[1][row]) - 1
            assert torch.equal(got[0][0][row, :emitted], want[0][row, :emitted]), (
                f"step {step} row {row} accepted prefix"
            )
        previous = want[0][torch.arange(batch, device=device), want[1] - 1].to(torch.int64)


def test_one_round_draft():
    """The Gumbel-max draw: greedy rows and proposals as the replicated sampler gives them, and
    sampled tokens distributed as the proposals."""
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.filtered_markov import (
        FilteredMarkovSampler,
    )

    batch = 2
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(2468)
    w1 = (torch.randn((VOCAB, 256), generator=gen, device=device) * 0.05).bfloat16()
    w2 = (torch.randn((VOCAB, 256), generator=gen, device=device) * 0.05).bfloat16()
    penalty, edits = _edit_tables(device, gen)
    slots = torch.tensor([3, 6], dtype=torch.int64, device=device)
    temps = torch.tensor([0.7, 0.0], device=device)
    reference = _metadata(batch, slots, temps, gen, device, penalty, edits)
    sampler = FilteredMarkovSampler(device, False, None, 0, max_rows=10)
    plans = _plans(device, w1, w2, cap=4)
    deferred = _defer_proposals(plans)
    metas = [_copy_meta(reference) for _ in range(RANKS)]
    streams = [torch.cuda.Stream(device) for _ in range(RANKS)]
    _warm(plans, reference, device)
    filters = (
        temps,
        torch.full((batch,), 2**31 - 1, dtype=torch.int32, device=device),
        torch.ones((batch,), device=device),
        torch.zeros((batch,), device=device),
    )
    previous = torch.randint(0, VOCAB, (batch,), generator=gen, device=device)

    def draw(draft):
        shards = [draft[..., r * SHARD : (r + 1) * SHARD].clone() for r in range(RANKS)]
        out = _draft_on_ranks(
            streams,
            deferred,
            lambda r: plans[r].draft(shards[r], previous, metas[r], temps).clone(),
        )
        for r in range(1, RANKS):
            assert torch.equal(out[r], out[0]), f"rank {r} drew other tokens"
        return out[0]

    def proposals():
        return torch.cat(
            [metas[r].draft_probs[slots][..., r * SHARD : (r + 1) * SHARD] for r in range(RANKS)],
            dim=-1,
        )

    # One dominant token per position: both samplers draw it, so every proposal row must match.
    draft = torch.randn((batch, 8, VOCAB), generator=gen, device=device) * 3
    peaks = torch.randint(0, VOCAB, (batch, 8, 1), generator=gen, device=device)
    draft.scatter_add_(2, peaks, torch.full((batch, 8, 1), 30.0, device=device))
    expected = sampler.sample(draft.clone(), previous, w1, w2, reference, filters)
    got = draw(draft)
    assert torch.equal(got[1], expected[1]), "greedy row"
    want = reference.draft_probs[slots]
    have = proposals()
    for row in range(batch):
        for k in range(8):
            if not torch.equal(got[row, :k], expected[row, :k]):
                break
            assert torch.equal(have[row, k], want[row, k]), f"row {row} position {k} proposals"

    # Rank 0 alone, its peer table pointing at its own buffer, which holds the other ranks' packets
    # for shards without a finite score. Eight likely first tokens: draws over many RNG offsets must
    # follow the first proposal row.
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.sharded_chain import (
        ShardedSampling,
        packet_bytes,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.sharded_markov_kernel import (
        BIG,
        DEPTH,
        RA,
        RB,
        ROW_PACKETS,
    )

    buffer = torch.full((packet_bytes(4) // 8,), -1, dtype=torch.int64, device=device)
    alone = ShardedSampling(
        0, [buffer.data_ptr()] * RANKS, device, w1, w2, max_rows=4, pdl=False, keepalive=buffer
    )
    epoch = int(alone.ctl[0])
    silent = int(torch.tensor([float("-inf")]).view(torch.int32))
    index, value = [], []
    for k in range(DEPTH):
        for row in range(batch):
            block = ((epoch & 1) * DEPTH + k) * alone.max_rows + row
            first = alone.regions["markov"] + block * ROW_PACKETS
            for sender in range(1, RANKS):
                index += [first + RA + 4 * sender + q for q in range(4)]
                value += [silent, BIG, silent, BIG]
                index += [first + RB + 4 * sender, first + RB + 4 * sender + 2]
                value += [0, 0]
    words = buffer.view(torch.int32).view(-1, 2)
    words[torch.tensor(index, device=device)] = torch.tensor(
        [[v, epoch] for v in value], dtype=torch.int32, device=device
    )
    likely = torch.randperm(SHARD, generator=gen, device=device)[:8]
    p = torch.tensor([0.3, 0.2, 0.15, 0.1, 0.1, 0.08, 0.04, 0.03], device=device)
    shard = torch.randn((batch, DEPTH, SHARD), generator=gen, device=device)
    shard[:, 0, likely] = (p.log() + 40.0) * temps[0]
    meta = _copy_meta(reference)
    draws = 1000
    first = torch.empty((draws,), dtype=torch.int64, device=device)
    for i in range(draws):
        meta.request_offsets[0] = 1_000_003 * (i + 1)
        first[i] = alone.draft(shard.clone(), previous, meta, temps)[0, 0]
    q = meta.draft_probs[slots[0], 0, likely]
    observed = (first.view(-1, 1) == likely.view(1, -1)).sum(0).double()
    assert int(observed.sum()) == draws, "a token outside the likely set"
    expect = q.double() * draws
    chi2 = float(((observed - expect) ** 2 / expect).sum())
    # The 0.1% critical value of chi-square with seven degrees of freedom.
    assert chi2 < 24.32, (
        f"chi-square {chi2:.1f}: observed {observed.tolist()}, expected {expect.tolist()}"
    )


def test_one_round_emission():
    """The Gumbel-max emission: counts, accepted prefixes and greedy rows as the replicated verifier
    gives them, and emitted tokens distributed as the residual weights."""
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative import sharded_verify as K
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.fused_logit_edits import (
        edit_linear_requests,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.linear_slot_verify import (
        verify_linear_rejection,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.sharded_chain import (
        TILES,
        _regions,
    )

    batch = 2
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(1357)
    w1 = (torch.randn((VOCAB, 256), generator=gen, device=device) * 0.05).bfloat16()
    w2 = (torch.randn((VOCAB, 256), generator=gen, device=device) * 0.05).bfloat16()
    penalty, edits = _edit_tables(device, gen)
    slots = torch.tensor([3, 6], dtype=torch.int64, device=device)
    temps = torch.tensor([1.0, 0.0], device=device)
    worker = _worker()
    reference = _metadata(batch, slots, temps, gen, device, penalty, edits)
    reference.draft_probs.copy_(
        torch.rand(reference.draft_probs.shape, generator=gen, device=device)
    )
    reference.draft_probs /= reference.draft_probs.sum(-1, keepdim=True)
    plans = _plans(device, w1, w2, cap=4)
    metas = [_copy_meta(reference) for _ in range(RANKS)]
    streams = [torch.cuda.Stream(device) for _ in range(RANKS)]
    _warm(plans, reference, device)
    for step in range(3):
        tokens = torch.randint(
            0, VOCAB, (batch, 8), generator=gen, device=device, dtype=torch.int32
        )
        target = torch.randn((9 * batch, VOCAB), generator=gen, device=device) * 4
        # Favor each request's drafts up to a random depth so prefixes of every length occur.
        depth = torch.randint(0, 10, (batch,), generator=gen, device=device)
        rows = torch.arange(9 * batch, device=device)
        position = rows % 9
        favored = (position < 8) & (position < depth.repeat_interleave(9))
        drafted = (
            tokens.to(torch.int64)
            .repeat_interleave(9, dim=0)
            .gather(1, position.clamp(max=7).view(-1, 1))
            .view(-1)
        )
        target[rows[favored], drafted[favored]] += 40.0
        seed = torch.randint(0, 2**62, (batch,), generator=gen, device=device)
        offset = torch.randint(0, 2**40, (batch,), generator=gen, device=device)
        edited = edit_linear_requests(target, tokens, slots, penalty, edits)
        want = verify_linear_rejection(
            edited, tokens, reference, seed, offset, pdl=False, worker=worker
        )
        got = _on_ranks(
            streams,
            lambda r: tuple(
                t.clone()
                for t in plans[r].verify(
                    target[:, r * SHARD : (r + 1) * SHARD].clone(), tokens, metas[r], seed, offset
                )
            ),
        )
        for r in range(RANKS):
            assert torch.equal(got[r][0], got[0][0]), f"step {step} rank {r} accepted tokens"
            assert torch.equal(got[r][1], want[1]), f"step {step} rank {r} counts"
        for row in range(batch):
            emitted = int(want[1][row]) - 1
            assert torch.equal(got[0][0][row, :emitted], want[0][row, :emitted]), "accepted prefix"
        assert torch.equal(got[0][0][1], want[0][1]), f"step {step} greedy row"

    # Rank 0 alone: its peer table points at its own buffer, which holds the other ranks' tile draws
    # for shards without a positive weight. The residual of eight likely tokens at position 0 is
    # [0.25, 0, 0.05, 0, 0.05, 0.06, 0, 0]: draws over many RNG offsets must follow it.
    cap = 4
    regions, total = _regions(cap)
    buffer = torch.full((total,), -1, dtype=torch.int64, device=device)
    peers = torch.full((RANKS,), buffer.data_ptr(), dtype=torch.int64, device=device)
    epoch = 1
    ctl = torch.tensor([epoch, 0, 0, 0], dtype=torch.int32, device=device)
    words = buffer.view(torch.int32).view(-1, 2)
    first = regions["emission"] + (epoch & 1) * cap * K.EMIT_PACKETS
    silent = int(torch.tensor([float("-inf")]).view(torch.int32))
    senders = torch.arange(TILES, RANKS * TILES, device=device)
    words[first + 2 * senders] = torch.tensor([silent, epoch], dtype=torch.int32, device=device)
    words[first + 2 * senders + 1] = torch.tensor([VOCAB, epoch], dtype=torch.int32, device=device)
    likely = torch.randperm(SHARD, generator=gen, device=device)[:8]
    probs = torch.zeros((9, SHARD), device=device)
    probs[0, likely] = torch.tensor([0.3, 0.2, 0.15, 0.1, 0.1, 0.08, 0.04, 0.03], device=device)
    proposals = torch.zeros((SLOTS, 8, VOCAB), device=device)
    proposals[3, 0, likely] = torch.tensor(
        [0.05, 0.3, 0.1, 0.2, 0.05, 0.02, 0.04, 0.24], device=device
    )
    one = dict(dtype=torch.int32, device=device)
    draft = torch.zeros((1, 8), **one)
    count = torch.ones((1,), **one)
    lengths = torch.full((1,), 8, **one)
    use_residual = torch.ones((1,), **one)
    selected = torch.ones((1,), device=device)
    accepted = torch.empty((1, 9), **one)
    seed = torch.full((1,), 12345, dtype=torch.int64, device=device)
    draws = 1000
    emitted = torch.empty((draws,), dtype=torch.int64, device=device)
    for i in range(draws):
        offset = torch.full((1,), 1_000_003 * (i + 1), dtype=torch.int64, device=device)
        K._shard_emission_draw[(TILES, 1)](
            probs,
            proposals,
            draft,
            slots[:1],
            lengths,
            SLOTS,
            count,
            selected,
            use_residual,
            seed,
            offset,
            peers,
            ctl,
            regions["emission"],
            0,
            CAP=cap,
            NCOL=SHARD,
            VOCAB=VOCAB,
            RANKS=RANKS,
            TILES=TILES,
            HAS_LENGTHS=True,
            PDL=False,
            num_warps=4,
            enable_fp_fusion=False,
        )
        K._emission_place[(1,)](
            draft,
            count,
            accepted,
            peers,
            ctl,
            regions["emission"],
            0,
            10**10,
            CAP=cap,
            VOCAB=VOCAB,
            RANKS=RANKS,
            TILES=TILES,
            PDL=False,
            num_warps=4,
        )
        emitted[i] = accepted[0, 0]
    residual = torch.tensor([0.25, 0.0, 0.05, 0.0, 0.05, 0.06, 0.0, 0.0], device=device)
    positive = residual > 0
    observed = (emitted.view(-1, 1) == likely.view(1, -1)).sum(0).double()
    assert int(observed.sum()) == draws, "a token outside the likely set"
    assert int(observed[~positive].sum()) == 0, "a token without residual weight"
    expect = (residual[positive] / residual.sum()).double() * draws
    chi2 = float(((observed[positive] - expect) ** 2 / expect).sum())
    # The 0.1% critical value of chi-square with three degrees of freedom.
    assert chi2 < 16.27, (
        f"chi-square {chi2:.1f}: observed {observed.tolist()}, expected {expect.tolist()}"
    )
