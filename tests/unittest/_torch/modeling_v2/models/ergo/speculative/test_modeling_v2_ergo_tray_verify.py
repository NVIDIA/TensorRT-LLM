# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP16 tray verification and drafting on vocabulary quarters, one member per GPU, against each owner's
replicated chain.

Each member shares only its own requests' state (tray slots, drafts, lengths, temperatures, shift, RNG) and
the tokens their bad words ban on each row, and gets every member's; proposal lengths are zero while the
latest drafts are with their owners.
Every member decides all tray requests and returns the same tokens. Each owner's target probabilities equal
its replicated chain's (edit_linear_requests and verify_linear_rejection over full rows): bit for bit while
the replicated sampler also splits rows eight ways (up to 32 rows), to FP32 rounding above. Counts and
accepted prefixes are the replicated chain's; greedy rows also emit the same token, sampled rows emit by
one-round Gumbel-max (as TP8 does). Drafting, with one dominant token per position so that the one-round
draw and the replicated sampler draw the same tokens: the tokens and every member's quarter of
the stored proposals equal the replicated sampler's, bit for bit. The worker's tray step, with the DEP16
head on the tray's quarters, gives each owner its replicated chain's counts and prefixes.
"""

import faulthandler
import gc
import pickle
import sys
import time
import traceback
from types import SimpleNamespace

import cloudpickle
import pytest
import torch
from mpi4py import MPI

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

VOCAB = 262144
MEMBERS = 4
NCOL = VOCAB // MEMBERS
# The engine's slot rows with overlap headroom (2 x 12 slots and the padding row): more than the tray's default.
SLOTS = 25
DUMMY = SLOTS - 1
TEMPERATURES = (1.0, 0.0, 0.7, 1.3)
# A rank that waits longer than this at a barrier fails: a peer raised or stalled.
BARRIER_S = 300
# A rank still in its task after this long prints its stack, again at each interval.
STACK_DUMP_S = 240
# The Ergo reasoning parser's thinking bad words as its tokenizer encodes them (<ctrl1> is 8).
ERGO_WORDS = ([8], [8, 9], [8, 248], [8, 1], [8, 10], [8, 11], [8, 7])

pytestmark = [
    pytest.mark.threadleak(enabled=False),
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (10, 3)
        or torch.cuda.device_count() < MEMBERS,
        reason="SM103 kernels on four GPUs",
    ),
]


def _engine():
    from tensorrt_llm._torch.speculative.interface import SpecWorkerBase

    class Worker:
        _compute_probs_from_logits = staticmethod(SpecWorkerBase._compute_probs_from_logits)
        _sample_from_logits = staticmethod(SpecWorkerBase._sample_from_logits)
        _unfiltered_sampling_params = staticmethod(SpecWorkerBase._unfiltered_sampling_params)

        def _block_emission_sampler(self, metadata, seed, offset):
            return SpecWorkerBase._block_emission_sampler(self, metadata, seed, offset)

    return Worker()


def _ban(edits, slot, words, tail):
    """``slot``'s bad words (token sequences, at most the tray's budget) and the last tokens of its sequence."""
    from tensorrt_llm._torch.speculative import logit_edits as E

    edits.ban_valid[slot] = False
    for k, word in enumerate(words):
        prefix = [int(t) for t in word[:-1]]
        edits.ban_prefixes[slot, k] = torch.tensor(
            [E._ANY_TOKEN] * (E._TAIL_LEN - len(prefix)) + prefix, dtype=torch.int32
        )
        edits.ban_tokens[slot, k] = int(word[-1])
        edits.ban_valid[slot, k] = True
    edits.tail[slot] = torch.as_tensor(tail, dtype=torch.int32)


def _owner(batch, member, gen, device):
    """One owner's replicated inputs: no penalties or biases, the shift on for most slots, and bad words on
    every other request: bans everywhere in two quarters, and rules that fire after its tail and after a
    draft, banning drafted tokens."""
    from tensorrt_llm._torch.speculative import logit_edits as E
    from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

    rules, tail, biases = E.MAX_BAD_WORDS, E._TAIL_LEN, E.MAX_BIAS_TOKENS
    slot_ids = torch.arange(SLOTS, device=device)
    penalty = SimpleNamespace(
        dummy_row=DUMMY,
        counts=torch.zeros((SLOTS, VOCAB), dtype=torch.int32, device=device),
        prompt_mask=torch.zeros((SLOTS, VOCAB // 32), dtype=torch.int32, device=device),
        repetition=torch.ones((SLOTS,), device=device),
        presence=torch.zeros((SLOTS,), device=device),
        frequency=torch.zeros((SLOTS,), device=device),
        active=torch.zeros((SLOTS,), dtype=torch.bool, device=device),
    )
    edits = SimpleNamespace(
        vocab_size=VOCAB,
        dummy_row=DUMMY,
        bias_ids=torch.zeros((SLOTS, biases), dtype=torch.int64, device=device),
        bias_values=torch.zeros((SLOTS, biases), device=device),
        ban_prefixes=torch.full(
            (SLOTS, rules, tail), E._ANY_TOKEN, dtype=torch.int32, device=device
        ),
        ban_tokens=torch.zeros((SLOTS, rules), dtype=torch.int64, device=device),
        ban_valid=torch.zeros((SLOTS, rules), dtype=torch.bool, device=device),
        tail=torch.full((SLOTS, tail), -2, dtype=torch.int32, device=device),
        tail_offsets=torch.arange(tail, dtype=torch.int64, device=device),
        shift_rows=((slot_ids + member) % 4 != 3).view(SLOTS, 1),
    )
    slots = torch.randperm(DUMMY, generator=gen, device=device)[:batch]
    if member == 3:
        slots[-1] = DUMMY  # graph padding
    temps = torch.tensor([TEMPERATURES[member]] * batch, device=device)
    proposals = torch.rand((SLOTS, 8, VOCAB), generator=gen, device=device) ** 4
    proposals /= proposals.sum(-1, keepdim=True)
    tokens = torch.randint(0, VOCAB, (batch, 8), generator=gen, device=device, dtype=torch.int32)
    rows = 9 * batch
    logits = torch.randn((rows, VOCAB), generator=gen, device=device) * 4
    # Favor each request's drafts up to a random depth so prefixes of every length occur.
    depth = torch.randint(0, 10, (batch,), generator=gen, device=device)
    row = torch.arange(rows, device=device)
    position = row % 9
    favored = (position < 8) & (position < depth.repeat_interleave(9))
    drafted = (
        tokens.to(torch.int64)
        .repeat_interleave(9, dim=0)
        .gather(1, position.clamp(max=7).view(-1, 1))
        .view(-1)
    )
    logits[row[favored], drafted[favored]] += 40.0
    for i in range(batch):
        slot = int(slots[i])
        if slot == DUMMY or (member + i) % 2:
            continue
        tail = torch.randint(0, VOCAB, (E._TAIL_LEN,), generator=gen, device=device).tolist()
        draft = tokens[i].tolist()
        j = (member + 3 * i) % 7
        quarter = (member + i) % 4
        words = [
            [quarter * NCOL + 1000 + i],
            [(quarter + 1) % 4 * NCOL + 2000 + i],
            [tail[-1], draft[0]],
            [draft[j], draft[j + 1]],
            [tail[-2], tail[-1], 77 + i],
            [VOCAB - 1, 5],
        ]
        _ban(edits, slot, words, tail)
    meta = SimpleNamespace(
        advanced_sampling_mode=AdvancedSamplingMode.FULL,
        batch_slot_ids=slots,
        draft_probs=proposals,
        draft_prob_lens=torch.randint(1, 9, (batch,), generator=gen, device=device).int(),
        dummy_slot_row=DUMMY,
        draft_probs_last_dim=0,
        penalty_state=penalty,
        logit_edit_state=edits,
        temperatures=temps.repeat_interleave(9),
        top_ks=torch.zeros((rows,), dtype=torch.int32, device=device),
        top_ps=torch.ones((rows,), device=device),
        min_ps=torch.zeros((rows,), device=device),
    )
    seed = torch.randint(0, 2**62, (batch,), generator=gen, device=device)
    offset = torch.randint(0, 2**40, (batch,), generator=gen, device=device)
    return SimpleNamespace(
        meta=meta, logits=logits, tokens=tokens, seed=seed, offset=offset, slots=slots
    )


def _barrier(name):
    """``MPI.COMM_WORLD.barrier()`` that raises after ``BARRIER_S`` seconds instead of waiting forever."""
    request = MPI.COMM_WORLD.Ibarrier()
    deadline = time.monotonic() + BARRIER_S
    while not request.Test():
        if time.monotonic() > deadline:
            raise TimeoutError(f"rank {MPI.COMM_WORLD.rank}: no peer reached barrier {name!r}")
        time.sleep(0.001)


def _release_peer_memory():
    """Every rank closes the previous test's peer mappings before any rank allocates new ones: a reused
    allocation must not be reached through a stale mapping."""
    gc.collect()
    torch.cuda.synchronize()
    _barrier("release")


def _markov_tables(gen, device):
    w1 = (torch.randn((VOCAB, 256), generator=gen, device=device) * 0.05).bfloat16()
    w2 = (torch.randn((VOCAB, 256), generator=gen, device=device) * 0.05).bfloat16()
    return w1, w2


def _member(batch, pdl, seed):
    """This rank's GPU, the tray's receive buffers, and its plan; every member builds the same inputs."""
    import tensorrt_llm
    from tensorrt_llm._torch.distributed.ll_exchange import _PeerBuffers
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.tray_chain import (
        TraySampling,
        packet_bytes,
    )
    from tensorrt_llm.mapping import Mapping

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    mapping = Mapping(world_size=MEMBERS, tp_size=MEMBERS, rank=rank)
    _release_peer_memory()
    buffers = _PeerBuffers.create(mapping, packet_bytes(batch), fill=0xFF)
    assert buffers is not None, "no peer memory on this tray"
    gen = torch.Generator(device=device).manual_seed(seed)
    w1, w2 = _markov_tables(gen, device)
    plan = TraySampling(
        rank,
        buffers.peer_ptrs,
        device,
        w1,
        w2,
        max_rows=batch,
        slot_capacity=SLOTS,
        pdl=pdl,
        keepalive=buffers,
    )
    return rank, device, gen, plan, (w1, w2)


def _verify(batch, pdl):
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.fused_logit_edits import (
        edit_linear_requests,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.linear_slot_verify import (
        verify_linear_rejection,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.tray_chain import TrayState

    rank, device, gen, plan, _ = _member(batch, pdl, 36 + batch)
    # Start beside the int32 wrap: no verification, state or bans epoch may take the 0xFF fill's tag -1.
    plan.ctl[:3] = torch.tensor([-2, -2, 2**31 - 2], dtype=torch.int32, device=device)
    engine = _engine()
    owners = [_owner(batch, m, gen, device) for m in range(MEMBERS)]
    columns = slice(rank * NCOL, (rank + 1) * NCOL)
    want, want_probs = [], []
    for o in owners:
        edited = edit_linear_requests(
            o.logits.clone(), o.tokens, o.slots, o.meta.penalty_state, o.meta.logit_edit_state
        )
        result = verify_linear_rejection(
            edited, o.tokens, o.meta, o.seed, o.offset, pdl=False, worker=engine, max_batch=16
        )
        assert result is not None
        want.append(result)
        rows = 9 * batch
        # The verifier zeroed the padding rows of its edited copy in place.
        probs = engine._compute_probs_from_logits(
            o.meta.advanced_sampling_mode,
            edited,
            o.meta.temperatures[:rows],
            o.meta.top_ks[:rows],
            o.meta.top_ps[:rows],
            o.meta.min_ps[:rows],
        )
        want_probs.append(probs[:, columns])

    # Every member's requests, member-major with tray slots, as each owner shares its own.
    expected = TrayState(
        slots=torch.cat(
            [
                torch.where(o.slots == DUMMY, MEMBERS * SLOTS - 1, m * SLOTS + o.slots)
                for m, o in enumerate(owners)
            ]
        ),
        tokens=torch.cat([o.tokens for o in owners]),
        # Graph padding has no proposals.
        lengths=torch.cat(
            [torch.where(o.slots == DUMMY, 0, o.meta.draft_prob_lens) for o in owners]
        ),
        temperatures=torch.cat([o.meta.temperatures for o in owners]),
        shift=torch.cat(
            [o.meta.logit_edit_state.shift_rows.view(-1)[o.slots].to(torch.uint8) for o in owners]
        ),
        seeds=torch.cat([o.seed for o in owners]),
        offsets=torch.cat([o.offset for o in owners]),
    )
    mine = owners[rank]

    def share():
        return plan.share(
            mine.slots,
            mine.tokens,
            mine.meta.draft_prob_lens,
            mine.meta.temperatures,
            mine.meta.temperatures[::9].contiguous(),
            mine.meta.logit_edit_state,
            mine.seed,
            mine.offset,
        )

    _barrier("verify start")
    # The latest drafts are with their owners: the tray verifies point masses.
    assert not share().lengths.any()
    # This member's quarter of every member's latest drafts is in the store.
    plan.store.copy_(torch.cat([o.meta.draft_probs[:, :, columns] for o in owners]))
    plan.drafted_on_tray(mine.slots)
    state = share()
    for name in ("slots", "tokens", "lengths", "temperatures", "shift", "seeds", "offsets"):
        assert torch.equal(getattr(state, name), getattr(expected, name)), name
    assert torch.equal(state.draft_temperatures, expected.temperatures[::9])
    quarter = torch.cat([o.logits[:, columns] for o in owners]).contiguous()
    accepted, counts = plan.verify(quarter, state)
    torch.cuda.synchronize()

    for m in range(MEMBERS):
        rows = slice(9 * m * batch, 9 * (m + 1) * batch)
        if 9 * batch <= 32:
            assert torch.equal(plan.probs[rows], want_probs[m]), f"owner {m} probabilities"
        else:
            torch.testing.assert_close(plan.probs[rows], want_probs[m], rtol=1e-5, atol=1e-10)
        mine = slice(m * batch, (m + 1) * batch)
        real = owners[m].slots != DUMMY
        assert torch.equal(counts[mine][real], want[m][1][real]), f"owner {m} counts"
        for i in torch.nonzero(real).flatten().tolist():
            n = int(counts[mine][i])
            got_row, want_row = accepted[mine][i], want[m][0][i]
            assert torch.equal(got_row[: n - 1], want_row[: n - 1]), f"owner {m} prefix"
            emitted = int(got_row[n - 1])
            if TEMPERATURES[m] == 0.0:
                assert emitted == int(want_row[n - 1]), f"owner {m} greedy emission"
            elif emitted // NCOL == rank:
                # A draw from the emitted row's weights: never a token the target rules out.
                assert want_probs[m][9 * i + n - 1, emitted % NCOL] > 0.0, f"owner {m} emission"
    _barrier("verify end")
    return accepted.cpu(), counts.cpu()


def _draft(batch):
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.filtered_markov import (
        FilteredMarkovSampler,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.linear_block_verify import (
        draft_rng_offsets,
    )
    from tensorrt_llm._torch.speculative.interface import _RNG_SLOT_SPAN

    rank, device, gen, plan, (w1, w2) = _member(batch, True, 77 + batch)
    sampler = FilteredMarkovSampler(device, False, None, 0, max_rows=16)
    owners = []
    for m in range(MEMBERS):
        slots = torch.randperm(DUMMY, generator=gen, device=device)[:batch]
        meta = SimpleNamespace(
            batch_slot_ids=slots,
            draft_probs=torch.zeros((SLOTS, 8, VOCAB), device=device),
            dummy_slot_row=DUMMY,
            request_seeds=torch.randint(0, 2**62, (batch,), generator=gen, device=device),
            request_offsets=torch.randint(0, 2**40, (batch,), generator=gen, device=device),
            rng_draft_slot=lambda step: 3 + step,
        )
        temps = torch.tensor([TEMPERATURES[m]] * batch, device=device)
        # One dominant token per position: both samplers draw it at every temperature here.
        draft = torch.randn((batch, 8, VOCAB), generator=gen, device=device) * 3
        peaks = torch.randint(0, VOCAB, (batch, 8, 1), generator=gen, device=device)
        draft.scatter_add_(2, peaks, torch.full((batch, 8, 1), 40.0, device=device))
        previous = torch.randint(0, VOCAB, (batch,), generator=gen, device=device)
        filters = (
            temps,
            torch.full((batch,), 2**31 - 1, dtype=torch.int32, device=device),
            torch.ones((batch,), device=device),
            torch.zeros((batch,), device=device),
        )
        want = sampler.sample(draft.clone(), previous, w1, w2, meta, filters)
        owners.append(
            SimpleNamespace(meta=meta, temps=temps, draft=draft, previous=previous, want=want)
        )

    slots = torch.cat([m * SLOTS + o.meta.batch_slot_ids for m, o in enumerate(owners)])
    temps = torch.cat([o.temps for o in owners])
    seeds = torch.cat([o.meta.request_seeds for o in owners])
    offsets = torch.cat(
        [
            draft_rng_offsets(o.meta.request_offsets, 0, batch, 8, 3, _RNG_SLOT_SPAN).view(batch, 8)
            for o in owners
        ]
    )
    columns = slice(rank * NCOL, (rank + 1) * NCOL)
    quarter = torch.cat([o.draft[:, :, columns] for o in owners]).contiguous()
    plan.ctl[0] += 1  # the verification opens each step's exchange epoch
    _barrier("draft start")
    previous = plan.share_previous(owners[rank].previous)
    assert torch.equal(previous, torch.cat([o.previous for o in owners]))
    tokens = plan.draft(quarter, previous, slots, temps, seeds, offsets).clone()
    torch.cuda.synchronize()

    for m, o in enumerate(owners):
        mine = slice(m * batch, (m + 1) * batch)
        assert torch.equal(tokens[mine], o.want.to(tokens.dtype)), f"owner {m} tokens"
        want = o.meta.draft_probs[o.meta.batch_slot_ids][..., columns]
        assert torch.equal(plan.store[slots[mine]], want), f"owner {m} proposals"
    _barrier("draft end")
    return tokens.cpu()


class _Head(torch.nn.Module):
    """The replicated DEP16 LM head's weight, as the DEP16 logits processor reads it."""

    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.out_features = weight.shape[0]


def _worker_step(batch, head_kernel=False):
    """The Ergo worker's tray step on every member: the DEP16 head keeps this member's quarter of all tray
    rows (with ``head_kernel``, from the head kernel, bit for bit), and verification gives each owner its
    replicated chain's counts and prefixes."""
    import tensorrt_llm
    from tensorrt_llm._torch.distributed.ll_exchange import _PeerBuffers
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
    from tensorrt_llm._torch.modeling_v2.models.ergo.ops.comm.ergo_shard_exchange import (
        ShardExchange,
        buffer_bytes,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.ops.gemm.ergo_head_projection import (
        HeadProjection,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.fused_logit_edits import (
        edit_linear_requests,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.linear_slot_verify import (
        verify_linear_rejection,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.ll_logits_ag import (
        AttentionDPLogitsProcessor,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.speculative.worker import ErgoDSparkWorker
    from tensorrt_llm._torch.modules.embedding import _matmul_with_output_dtype
    from tensorrt_llm._torch.speculative.interface import (
        _RNG_SLOT_SPAN,
        SpecMetadata,
        SpeculativeDecodingMode,
    )
    from tensorrt_llm.mapping import Mapping

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    mapping = Mapping(world_size=MEMBERS, tp_size=MEMBERS, rank=rank, gpus_per_node=MEMBERS)
    gen = torch.Generator(device=device).manual_seed(55 + batch)
    head = _Head((torch.randn((VOCAB, 8192), generator=gen, device=device) * 0.05).bfloat16())
    w1, w2 = _markov_tables(gen, device)
    # The tray's members are ranks 0-3 of the DEP16 exchange; no tray call reaches the others.
    _release_peer_memory()
    buffers = _PeerBuffers.create(mapping, buffer_bytes(16), fill=0)
    assert buffers is not None, "no peer memory on this tray"
    exchange = ShardExchange(rank, buffers.peer_ptrs + [buffers.local_ptr] * 12, device, buffers)
    exchange.compile()
    plans = {}
    if head_kernel:
        for width in (9, 8):
            rows = MEMBERS * width * batch
            plans[(rows, NCOL)] = HeadProjection(device, rows, 8192, NCOL, get_env_enable_pdl())
    processor = AttentionDPLogitsProcessor(
        head, rank, 16, allow_context_logits_plan=False, exchange=exchange, head_plans=plans
    )
    worker = ErgoDSparkWorker(
        SimpleNamespace(
            max_draft_len=8,
            spec_dec_mode=SpeculativeDecodingMode.DSPARK,
            use_rejection_sampling=True,
            enable_penalty=True,
            attention_backend="TRTLLM",
        ),
        mapping,
    )
    assert worker.enable_tray_sampling(SimpleNamespace(markov_w1=w1, markov_w2=w2), processor, True)

    owners = [_owner(batch, m, gen, device) for m in range(MEMBERS)]
    # Every request carries the Ergo reasoning parser's thinking bad words; the first one's tail ends in
    # <ctrl1> (8), which fires their second tokens on its first row.
    for o in owners:
        for i, slot in enumerate(o.slots.tolist()):
            if slot != DUMMY:
                _ban(o.meta.logit_edit_state, slot, ERGO_WORDS, [3] * 14 + [8 if i == 0 else 3])
    hidden = torch.randn((MEMBERS * 9 * batch, 8192), generator=gen, device=device).bfloat16()
    depth = torch.randint(0, 9, (batch, 1), generator=gen, device=device)
    # Each member's tray GEMM; the owners' chain reads the four quarters of its rows.
    quarters = [
        _matmul_with_output_dtype(hidden, head.weight[q * NCOL : (q + 1) * NCOL], torch.float32)
        for q in range(MEMBERS)
    ]
    mine = owners[rank]
    rows = slice(9 * rank * batch, 9 * (rank + 1) * batch)
    logits = torch.cat([q[rows] for q in quarters], dim=1)
    # Draft the target's top tokens up to a random depth so prefixes of every length occur.
    top = logits.view(batch, 9, VOCAB)[:, :8].argmax(-1).to(torch.int32)
    tokens = torch.where(torch.arange(8, device=device) < depth, top, mine.tokens)
    meta = mine.meta
    # Proposals as the previous tray step left them: this member's quarter of every member's.
    columns = slice(rank * NCOL, (rank + 1) * NCOL)
    store = torch.cat([o.meta.draft_probs[:, :, columns] for o in owners])
    # Each owner's first request just joined: its proposals are point masses at its draft tokens in
    # its owner row (as a received request's), while its store rows are stale.
    joined = int(mine.slots[0])
    meta.draft_probs[joined] = 0.0
    meta.draft_probs[joined].scatter_(1, tokens[0].long()[:, None], 1.0)

    spec = SpecMetadata(
        max_num_requests=SLOTS,
        max_draft_len=8,
        max_total_draft_tokens=8,
        runtime_draft_len=8,
        draft_tokens=tokens.reshape(-1),
        is_all_greedy_sample=False,
        is_all_temperature_only=True,
        use_rejection_sampling=True,
        enable_penalty=True,
        is_cuda_graph=True,
    )
    for name in (
        "batch_slot_ids",
        "draft_probs",
        "draft_prob_lens",
        "dummy_slot_row",
        "penalty_state",
        "logit_edit_state",
        "temperatures",
        "advanced_sampling_mode",
        "top_ks",
        "top_ps",
        "min_ps",
    ):
        setattr(spec, name, getattr(meta, name))
    spec.request_temperatures = meta.temperatures[::9].contiguous()
    spec.request_top_ks = torch.zeros((batch,), dtype=torch.int32, device=device)
    spec.request_top_ps = torch.ones((batch,), device=device)
    spec.request_min_ps = torch.zeros((batch,), device=device)
    spec.request_seeds = mine.seed
    spec.request_offsets = mine.offset
    # The owner's replicated chain (before the worker's step commits penalties and tails).
    edited = edit_linear_requests(
        logits.clone(), tokens, mine.slots, meta.penalty_state, meta.logit_edit_state
    )
    offset = mine.offset + spec.rng_accept_slot * _RNG_SLOT_SPAN
    want = verify_linear_rejection(
        edited, tokens, meta, mine.seed, offset, pdl=False, worker=_engine(), max_batch=16
    )
    assert want is not None
    attn = SimpleNamespace(
        num_seqs=batch, num_contexts=0, is_cuda_graph=True, all_rank_num_tokens=[9 * batch] * 16
    )
    plan = worker._tray.plan
    # As the engine's first eager step does: the slot tables follow the engine's slot rows.
    plan.bind_slots(SLOTS)
    plan.store.copy_(store)
    plan.drafted_on_tray(mine.slots)
    worker.release_tray_slot(joined)

    _barrier("worker start")
    local = worker.target_logits(hidden[rows], head, processor, attn, spec, None)
    assert spec.sharded_target_logits
    assert torch.equal(local, quarters[rank])
    accepted, counts = worker.sample_and_accept_draft_tokens(local, attn, spec)
    torch.cuda.synchronize()

    real = mine.slots != DUMMY
    # The joined request matches its owner's chain only when verified against its point masses.
    assert torch.equal(counts[real], want[1][real]), "counts"
    for i in torch.nonzero(real).flatten().tolist():
        n = int(counts[i])
        assert torch.equal(accepted[i, : n - 1], want[0][i, : n - 1]), "prefix"
        if TEMPERATURES[rank] == 0.0:
            assert int(accepted[i, n - 1]) == int(want[0][i, n - 1]), "greedy emission"
    if rank == 0:
        # The words' tokens are in member 0's quarter: <ctrl1> is banned on every real row, the second
        # tokens on the first row of each member's first request.
        rows = torch.cat([(o.slots != DUMMY).repeat_interleave(9) for o in owners])
        assert torch.all(local[rows, 8] == -float("inf")), "<ctrl1>"
        first = [9 * m * batch for m, o in enumerate(owners) if int(o.slots[0]) != DUMMY]
        assert torch.all(local[first][:, [9, 248, 1, 10, 11, 7]] == -float("inf")), "after <ctrl1>"
    _barrier("worker end")
    return accepted.cpu(), counts.cpu()


def _run(fn, *args):
    # A rank stalled in its task prints its stack; run with pytest -s to see the ranks' output.
    faulthandler.dump_traceback_later(STACK_DUMP_S, repeat=True)
    try:
        with torch.inference_mode():
            return fn(*args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize("mpi_pool_executor", [MEMBERS], indirect=True)
@pytest.mark.parametrize("batch,pdl", [(1, False), (4, True), (12, True)])
def test_tray_verify_matches_owner_chains(mpi_pool_executor, batch, pdl):
    results = list(
        mpi_pool_executor.map(_run, [_verify] * MEMBERS, [batch] * MEMBERS, [pdl] * MEMBERS)
    )
    for accepted, counts in results[1:]:
        assert torch.equal(accepted, results[0][0]) and torch.equal(counts, results[0][1])


@pytest.mark.parametrize("mpi_pool_executor", [MEMBERS], indirect=True)
@pytest.mark.parametrize("batch", [4, 12])
def test_tray_draft_matches_owner_samplers(mpi_pool_executor, batch):
    results = list(mpi_pool_executor.map(_run, [_draft] * MEMBERS, [batch] * MEMBERS))
    for tokens in results[1:]:
        assert torch.equal(tokens, results[0])


@pytest.mark.parametrize("mpi_pool_executor", [MEMBERS], indirect=True)
@pytest.mark.parametrize("batch,head_kernel", [(3, False), (8, False), (8, True)])
def test_worker_tray_step_matches_owner_chains(mpi_pool_executor, batch, head_kernel):
    # At 3 requests per rank the DEP16 head would otherwise split over all sixteen ranks.
    results = list(
        mpi_pool_executor.map(
            _run, [_worker_step] * MEMBERS, [batch] * MEMBERS, [head_kernel] * MEMBERS
        )
    )
    assert len(results) == MEMBERS
