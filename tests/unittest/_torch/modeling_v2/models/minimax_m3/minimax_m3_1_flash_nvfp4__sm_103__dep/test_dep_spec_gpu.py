# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1 sm_103 DEP ModelCore's speculative step kernels against the stock path.

* Block verification (`spec.block_verify`) gives `block_verification.block_verify`'s accepted tokens and counts,
  computes the stock look-ahead masses and hands the emitted-token sampler the same weights, bit for bit: per-slot
  draft store read in place and gathered rows, vocabularies of one chunk, across a chunk boundary and the model's at 1
  to 24 requests (DEP32's about 3 per rank, DEP16's about 11 and its largest graph, 19), drafts that are not
  distributions or give their token no mass, and a draft that equals the target. With fixed proposals (`prob_lens`),
  read in place, it gives what the stock path gives on the gathered rows with those positions one-hot
  (`interface._fixed_proposals`), without reading the stored rows there: no, some and every position fixed, a padding
  row (length 0), a drafted token outside the vocabulary, and in a CUDA graph, its look-ahead sums side by side on
  private streams (`ops/m31_look_ahead_sums`), replayed with other operands and lengths at 1 to 24 requests; operands
  outside the contract decline.
* The step tail's verify launch gives the strict acceptance (natural, fixed and fractional forced acceptance with the
  same counter bump) and the KV-length increment and rewind amount, and its post launch the next input tokens and the
  rewind, as the stock lines do.
  With the engine's real-draft row mask, the forced counts land on the marked rows only and the others keep their
  natural counts, as in `fused_accept.fused_strict_accept`.
* The post-draft KV rewind the step tail defers to the next-input-tokens launch, captured in a CUDA graph and replayed
  with other acceptance counts, gives the stock tokens and the stock rewound KV lengths, with the fused launch and
  with the fallback it takes for operands that launch declines.
* The step tail's forced acceptance and draft-forward KV bookkeeping give `_apply_force_accepted_tokens`' counts and
  counter, and `_prepare_kv_for_draft_forward`' increment and rewind amount.
* The q / k norm + RoPE append writes an FP8 E4M3 draft pool exactly as flashinfer's append of the saturating
  FP8 conversion does.
* The drafter's block-table refresh (`glue.refresh_tables`) gives `decode_draft_block_table`'s tables and extent
  counts on the DEP recipes' table width (32772 entries) and a narrow one, with gaps and empty rows.
* The drafter forward's fused index prelude gives `dflash_paged_indices`' seven tensors across a page boundary and
  with strided query positions, and declines strided context lengths.
* The vocab-parallel LM head's shard GEMM, at the cuBLASLt configuration its setup fixes for each row count, gives the
  stock head's bits for that row count's rows on the first, a middle and the last vocab shard, node-local (4 shards)
  and wide (16 shards). Dropping the hand-offs of a failed step waits for a pull still writing a head output before
  the current stream reuses that output.
* The fused fp32 LM head gives `lm_head(x).float()` bit for bit at this ModelCore's head shape for the row counts
  it takes, and declines one row and a head that writes fp32 logits.
* `later_key_merge.merge_later_keys`, at DSpark's block 7 and at block 8, agrees with a float64 merge of the same
  operands and with the stock `dflash_merge_future_block_attention` at 1 to 24 requests, and FP8 E4M3 block keys and
  values give the bits of their bf16 widening. On FP8 E4M3 block keys and values with a finite right window, it
  agrees with the stock merge at the PDL request limit and one request past it.
* `decode_merge.decode_merge` gives, bit for bit, FlashInfer's trtllm-gen decode with `return_lse` followed by
  `later_key_merge.launch` on that log-sum-exp, at blocks 7 and 8, on bf16 and FP8 E4M3 draft pools, without and with
  PDL.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.spec import (  # noqa: E501
        block_verify,
        decode_merge,
        forward_indices,
        fused_lmhead,
        glue,
        later_key_merge,
        lmhead_tp,
        qk_norm_rope,
        tail,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.m31_look_ahead_sums import (
    prepare_look_ahead_sums,
)
from tensorrt_llm._torch.speculative import block_verification as stock_bv
from tensorrt_llm._torch.speculative.fused_accept import fused_strict_accept
from tensorrt_llm._torch.speculative.spec_tail_kernels import (
    decode_draft_block_table,
    strict_accept,
)

__extra_import_path__ = [".."]
from _m3_test_inputs import stock_look_ahead_masses  # noqa: E402


def _sm103() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


needs_sm103 = pytest.mark.skipif(not _sm103(), reason="needs an sm_103 GPU")


def _kv_for_pool(x: torch.Tensor, pool_dtype: torch.dtype) -> torch.Tensor:
    """`x` as a draft KV pool of `pool_dtype` stores it: for FP8 E4M3, at unit scale, saturated to the finite range."""
    if x.dtype == pool_dtype:
        return x
    if pool_dtype == torch.float8_e4m3fn:
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        return x.clamp(min=-fp8_max, max=fp8_max).to(pool_dtype)
    return x.to(pool_dtype)


def _recording_sampler(seed, offset, seen):
    def sample(weights):
        seen.append(weights.clone())
        uniforms = stock_bv.counter_uniforms(seed + 7, offset, 1)[:, 0]
        return stock_bv.sample_from_weights(weights, uniforms)

    return sample


_EDGES = ("none", "nan_row", "zero_row", "zero_token", "above_one", "exact")


def _record_masses(monkeypatch):
    """Keep a copy of each look-ahead mass tensor `verify` hands the bound emit op (its `mass` argument), in call
    order. Patches the bound op, so it goes after the last `bind`."""
    emit = block_verify._Ops.emit
    at = [a.name for a in emit.default._schema.arguments].index("mass")
    seen = []

    def record(*args):
        seen.append(args[at].clone())
        return emit(*args)

    monkeypatch.setattr(block_verify._Ops, "emit", record)
    return seen


@needs_sm103
@pytest.mark.parametrize(
    "vocab, batch, num_drafts, edge, in_place",
    [(8196, 5, 7, edge, True) for edge in _EDGES]
    + [(8196, 5, 7, "none", False), (4096, 5, 1, "none", True), (4096, 5, 1, "none", False)]
    + [(200064, b, 7, "none", True) for b in (1, 2, 3, 11, 16, 19, 24)],
)
def test_block_verify_matches_stock(vocab, batch, num_drafts, edge, in_place, monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        native_ops,
    )

    block_verify.bind(native_ops)
    masses = _record_masses(monkeypatch)
    g = torch.Generator(device="cuda")
    g.manual_seed(vocab * 31 + num_drafts)
    for temperature in (0.3, 1.0, 3.0):
        logits = torch.randn(batch, num_drafts + 1, vocab, device="cuda", generator=g) * 3
        target = torch.softmax(logits / temperature, -1).contiguous()
        draft = torch.softmax(
            logits[:, :num_drafts]
            + torch.randn(batch, num_drafts, vocab, device="cuda", generator=g) * 0.5,
            -1,
        )
        tokens = torch.multinomial(draft.reshape(-1, vocab), 1, generator=g).reshape(
            batch, num_drafts
        )
        tokens = tokens.to(torch.int32)
        r, j = 1, num_drafts - 1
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
        if in_place:
            slots = batch + 3
            store = torch.rand(slots, num_drafts + 2, vocab + 64, device="cuda", generator=g)
            slot_ids = torch.randperm(slots, device="cuda", generator=g)[:batch].contiguous()
            store[slot_ids, :num_drafts, :vocab] = draft
            rows, ids, gathered = store, slot_ids, store[slot_ids, :num_drafts, :vocab]
        else:
            rows, ids, gathered = draft.contiguous(), None, draft.contiguous()
        seen_stock, seen = [], []
        expected = stock_bv.block_verify(
            tokens,
            gathered,
            target,
            stock_bv.counter_uniforms(seed, offset, num_drafts),
            sample_emitted=_recording_sampler(seed, offset, seen_stock),
        )
        got = block_verify.verify(
            rows, ids, tokens, target, seed, offset, _recording_sampler(seed, offset, seen)
        )
        assert got is not None
        assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1])
        assert torch.equal(seen[0].view(torch.int32), seen_stock[0].view(torch.int32))
        # The masses feed the thresholds h: a mismatch that happens not to flip a token here is still caught.
        want_masses = stock_look_ahead_masses(tokens, gathered, target)
        assert torch.equal(masses[-1].view(torch.int32), want_masses.view(torch.int32))


def _fixed_proposal_case(g, num_drafts, vocab, lens):
    """Operands with fixed proposals from `lens` on; the store holds NaN there, which a read would carry out."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        native_ops,
    )

    block_verify.bind(native_ops)
    batch = len(lens)
    logits = torch.randn(batch, num_drafts + 1, vocab, device="cuda", generator=g) * 3
    target = torch.softmax(logits, -1).contiguous()
    draft = torch.softmax(
        logits[:, :num_drafts]
        + torch.randn(batch, num_drafts, vocab, device="cuda", generator=g) * 0.5,
        -1,
    )
    tokens = torch.multinomial(draft.reshape(-1, vocab), 1, generator=g).reshape(batch, num_drafts)
    tokens = tokens.to(torch.int32)
    seed = torch.randint(0, 2**62, (batch,), device="cuda", generator=g)
    offset = torch.randint(0, 2**40, (batch,), device="cuda", generator=g)
    slots = batch + 3
    store = torch.rand(slots, num_drafts + 2, vocab + 64, device="cuda", generator=g)
    slot_ids = torch.randperm(slots, device="cuda", generator=g)[:batch].contiguous()
    store[slot_ids, :num_drafts, :vocab] = draft
    for r, n in enumerate(lens):
        store[slot_ids[r], n:num_drafts] = float("nan")
    prob_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    return target, tokens, seed, offset, store, slot_ids, prob_lens


@needs_sm103
@pytest.mark.parametrize(
    "vocab, lens",
    [
        (8196, [7, 7, 7]),
        (8196, [0, 3, 7]),
        (8196, [1, 6, 2]),
        (8196, [0, 0, 0]),
        (200064, [7, 4]),
        (200064, [0, 7, 2, 5]),
    ],
)
def test_block_verify_reads_fixed_proposals_in_place(vocab, lens):
    from tensorrt_llm._torch.speculative.interface import _fixed_proposals

    g = torch.Generator(device="cuda")
    g.manual_seed(vocab + 17 * sum(lens) + len(lens))
    num_drafts = 7
    target, tokens, seed, offset, store, slot_ids, prob_lens = _fixed_proposal_case(
        g, num_drafts, vocab, lens
    )
    if lens[0] < num_drafts:
        # A drafted token outside the vocabulary at a fixed position: an all-zero proposal row.
        tokens[0, num_drafts - 1] = vocab + 5
    rows = _fixed_proposals(store[slot_ids, :num_drafts, :vocab], tokens, prob_lens)
    seen_stock, seen = [], []
    expected = stock_bv.block_verify(
        tokens,
        rows,
        target,
        stock_bv.counter_uniforms(seed, offset, num_drafts),
        sample_emitted=_recording_sampler(seed, offset, seen_stock),
    )
    got = block_verify.verify(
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
    assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1])
    assert torch.equal(seen[0].view(torch.int32), seen_stock[0].view(torch.int32))


@needs_sm103
@pytest.mark.parametrize("batch", [1, 2, 3, 11, 16, 19, 24])
def test_block_verify_fixed_proposals_replay_in_a_cuda_graph(batch, monkeypatch):
    """Captured with fixed proposals and the look-ahead sums side by side on private streams, the graph's replays
    follow the operands and lengths written into its inputs (and never read the stored rows of the positions they
    fix): the stock tokens, counts, emitted-row weights and look-ahead masses, bit for bit."""
    from tensorrt_llm._torch.speculative.interface import _fixed_proposals

    g = torch.Generator(device="cuda")
    g.manual_seed(5 + batch)
    num_drafts, vocab = 7, 200064
    prepare_look_ahead_sums(torch.cuda.current_device(), num_drafts - 1)
    replays = (
        [num_drafts] * batch,
        [(3 * r) % (num_drafts + 1) for r in range(batch)],
        [(5 + 3 * r) % (num_drafts + 1) for r in range(batch)],
    )
    inputs, *fresh = (
        _fixed_proposal_case(g, num_drafts, vocab, lens)
        for lens in ([num_drafts] * batch, *replays)
    )
    target, tokens, seed, offset, store, slot_ids, prob_lens = inputs
    masses = _record_masses(monkeypatch)
    seen = []
    sample = _recording_sampler(seed, offset, seen)

    block_verify.verify(store, slot_ids, tokens, target, seed, offset, sample, prob_lens=prob_lens)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = block_verify.verify(
            store, slot_ids, tokens, target, seed, offset, sample, prob_lens=prob_lens
        )
    assert out is not None
    weights, mass = seen[-1], masses[-1]
    for lens, operands in zip(replays, fresh):
        for dst, src in zip(inputs, operands):
            dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
        rows = _fixed_proposals(store[slot_ids, :num_drafts, :vocab], tokens, prob_lens)
        want_weights = []
        want = stock_bv.block_verify(
            tokens,
            rows,
            target,
            stock_bv.counter_uniforms(seed, offset, num_drafts),
            sample_emitted=_recording_sampler(seed, offset, want_weights),
        )
        want_masses = stock_look_ahead_masses(tokens, rows, target)
        assert torch.equal(out[0], want[0]) and torch.equal(out[1], want[1]), lens
        assert torch.equal(weights.view(torch.int32), want_weights[0].view(torch.int32)), lens
        assert torch.equal(mass.view(torch.int32), want_masses.view(torch.int32)), lens


@needs_sm103
def test_block_verify_declines_fixed_proposals_outside_the_contract():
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
        torch.zeros(2, dtype=torch.int32),
    ):
        assert (
            block_verify.verify(draft, None, tokens, target, seed, seed, never, prob_lens=prob_lens)
            is None
        )


@needs_sm103
@pytest.mark.parametrize("requests", [1, 256])
@pytest.mark.parametrize("force", [0.0, 2.0, 2.6])
def test_tail_launches_match_stock(requests, force):
    g = torch.Generator(device="cuda")
    g.manual_seed(requests * 131 + 7)
    n, k = requests, 7
    target = torch.randint(0, 50, (n * (k + 1),), device="cuda", generator=g)
    draft = target.view(n, k + 1)[:, :k].to(torch.int32).clone()
    cut = torch.randint(0, k + 1, (n, 1), device="cuda", generator=g)
    draft = torch.where(torch.arange(k, device="cuda") >= cut, (draft + 1) % 50, draft)

    params = None
    counters = []
    if force:
        whole = int(force)
        frac = force - whole
        base, top = min(whole + 1, k + 1), k + 1
        pool = torch.rand(1 << 16, device="cuda", generator=g)
        counters = [torch.tensor(41, dtype=torch.int64, device="cuda") for _ in range(2)]
        params = [(base, top, frac, pool, c, 6007, 1009, 1 << 16) for c in counters]
    if params is None:
        stock_accepted, stock_counts = strict_accept(target, draft, 0, n)
    else:
        stock_accepted, stock_counts = fused_strict_accept(target, draft, 0, n, params[0])
    kv = torch.randint(0, 1000, (n,), device="cuda", generator=g, dtype=torch.int32)
    kv_after = kv + 1
    accepted, counts, amount = tail.verify_accept(
        target, draft, n, None if params is None else params[1], kv
    )
    assert torch.equal(accepted, stock_accepted) and torch.equal(counts, stock_counts)
    assert torch.equal(kv, kv_after) and torch.equal(amount, 1 - stock_counts)
    if counters:
        assert torch.equal(counters[0], counters[1])

    order = torch.randperm(n + 2, device="cuda", generator=g)[:n].to(torch.int32).contiguous()
    rows = torch.randint(0, 50, (n + 2, k + 1), device="cuda", generator=g, dtype=torch.int32)
    next_draft = torch.randint(0, 50, (n, k), device="cuda", generator=g, dtype=torch.int32)
    expected = torch.concat([rows[order[:n], counts - 1].unsqueeze(1), next_draft], dim=1)
    kv_rewound = kv.clone()
    kv_rewound[0:n] -= amount
    kv_rewound[0:n].clamp_(min=0)
    out = tail.post_tokens(rows, counts, order, next_draft, n, kv, amount)
    assert torch.equal(out, expected) and torch.equal(kv, kv_rewound)


@needs_sm103
@pytest.mark.parametrize("requests", [3, 256])
@pytest.mark.parametrize("force", [0.0, 2.0, 2.6])
def test_forced_acceptance_follows_draft_availability(requests, force):
    g = torch.Generator(device="cuda")
    g.manual_seed(requests * 17 + 3)
    n, k = requests, 7
    target = torch.randint(0, 50, (n * (k + 1),), device="cuda", generator=g)
    draft = target.view(n, k + 1)[:, :k].to(torch.int32).clone()
    real = torch.arange(n, device="cuda") % 2 == 0
    # Rows outside the mask reject their first draft, so a forced count there would show.
    cut = torch.randint(0, k + 1, (n, 1), device="cuda", generator=g).masked_fill(~real[:, None], 0)
    draft = torch.where(torch.arange(k, device="cuda") >= cut, (draft + 1) % 50, draft)
    _, natural = strict_accept(target, draft, 0, n)

    params = None
    counters = [torch.tensor(9, dtype=torch.int64, device="cuda") for _ in range(2)]
    if force:
        whole = int(force)
        frac = force - whole
        base, top = min(whole + 1, k + 1), k + 1
        pool = torch.rand(1 << 16, device="cuda", generator=g)
        params = [(base, top, frac, pool, c, 6007, 1009, 1 << 16) for c in counters]
        stock_accepted, stock_counts = fused_strict_accept(
            target, draft, 0, n, params[0], real_draft_rows=real
        )
    else:
        stock_accepted, stock_counts = strict_accept(target, draft, 0, n)
    kv = torch.randint(0, 1000, (n,), device="cuda", generator=g, dtype=torch.int32)
    kv_after = kv + 1
    accepted, counts, amount = tail.verify_accept(
        target, draft, n, None if params is None else params[1], kv, real_rows=real
    )
    assert torch.equal(accepted, stock_accepted) and torch.equal(counts, stock_counts)
    assert torch.equal(counts[~real], natural[~real])
    assert torch.equal(kv, kv_after) and torch.equal(amount, 1 - stock_counts)
    assert torch.equal(counters[0], counters[1])


def _stock_force(nacc, nc, k, force, pool, counter):
    """`SpecWorkerBase._apply_force_accepted_tokens`' lines after its early returns."""
    whole = int(force)
    frac = force - whole
    top = k + 1
    base = min(whole + 1, top)
    if frac > 0.0 and base < top:
        counter += 1
        slots = torch.arange(nacc.shape[0] - nc, device=nacc.device, dtype=torch.int64)
        extra = (pool[(counter * 6007 + slots * 1009) & ((1 << 16) - 1)] < frac).to(nacc.dtype)
        nacc[nc:] = (base + extra).clamp_(max=top)
    else:
        nacc[nc:] = base


@needs_sm103
@pytest.mark.parametrize("dtype, num_contexts, batch", [(torch.int32, 0, 8), (torch.int64, 2, 300)])
@pytest.mark.parametrize("force", [2.0, 2.6])
def test_bookkeeping_matches_stock(dtype, num_contexts, batch, force):
    g = torch.Generator(device="cuda")
    g.manual_seed(batch)
    k = 7
    pool = torch.rand(1 << 16, device="cuda", generator=g)

    class _Worker:
        counter = torch.tensor([5], dtype=torch.int64, device="cuda")

        def _fused_force_params(self, draft_len, spec_metadata, device):
            whole = int(force)
            frac = force - whole
            base, top = min(whole + 1, draft_len + 1), draft_len + 1
            if frac > 0.0 and base < top:
                return (base, top, frac, pool, self.counter, 6007, 1009, 1 << 16)
            return (base, top, 0.0, None, None, 6007, 1009, 1 << 16)

    worker = _Worker()
    step_tail = tail.DepSpecTail()
    start = torch.randint(1, k + 2, (num_contexts + batch,), device="cuda", generator=g).to(dtype)
    stock_counts, counts = start.clone(), start.clone()
    stock_counter = worker.counter.clone()
    kv = torch.randint(
        0, 5000, (num_contexts + batch,), device="cuda", generator=g, dtype=torch.int32
    )
    kv_after = kv.clone()
    kv_after[num_contexts:] += 1

    def step():
        forced = step_tail.force_accept(worker, counts, num_contexts, k)
        return forced, step_tail.kv_rewind(counts, kv, num_contexts, num_contexts + batch)

    def check(forced, amount):
        _stock_force(stock_counts, num_contexts, k, force, pool, stock_counter)
        assert forced is counts and torch.equal(counts, stock_counts)
        assert torch.equal(worker.counter, stock_counter)
        assert torch.equal(amount, 1 - stock_counts[num_contexts:])
        assert torch.equal(kv, kv_after)

    check(*step())


class _Norm:
    def __init__(self, weight):
        self.weight = weight
        self.variance_epsilon = 1e-6
        self.use_gemma = False
        self.use_cuda_tile = False


@needs_sm103
@pytest.mark.parametrize("scale", [1.0, 900.0])
def test_qk_norm_rope_append_writes_fp8_pool_as_stock(scale):
    import flashinfer

    g = torch.Generator(device="cuda")
    g.manual_seed(3)
    requests, block, hq, hkv, hd, page, pages = 7, 8, 4, 1, 128, 16, 40
    rows = requests * block
    qkv = (torch.randn(rows, (hq + 2 * hkv) * hd, device="cuda", generator=g) * scale).bfloat16()
    q_norm = _Norm(torch.randn(hd, device="cuda", generator=g).bfloat16())
    k_norm = _Norm((torch.randn(hd, device="cuda", generator=g) * scale).bfloat16())
    positions = torch.randint(0, 4000, (rows,), device="cuda", generator=g).int()
    cos_sin = torch.randn(4096, hd, device="cuda", generator=g).contiguous()
    batch = torch.arange(requests, device="cuda", dtype=torch.int32).repeat_interleave(block)
    first = (
        torch.randint(0, 48, (requests,), device="cuda", generator=g).int().repeat_interleave(block)
    )
    append_pos = first + torch.arange(block, device="cuda", dtype=torch.int32).repeat(requests)
    indptr = torch.arange(0, (requests + 1) * 4, 4, device="cuda", dtype=torch.int32)
    indices = torch.randperm(pages, device="cuda", generator=g)[: requests * 4].int()
    pool = _kv_for_pool(
        torch.randn(pages, 2, hkv, page, hd, device="cuda", generator=g).bfloat16(),
        torch.float8_e4m3fn,
    )
    expected = pool.clone()
    _, k = qk_norm_rope.qk_norm_rope_append(
        qkv, hq * hd, hkv * hd, hd, q_norm, k_norm, positions, cos_sin, True,
        pool, batch, append_pos, indices, indptr,
    )  # fmt: skip
    value = qkv[:, (hq + hkv) * hd :].reshape(rows, hkv, hd)
    flashinfer.page.append_paged_kv_cache(
        _kv_for_pool(k.reshape(rows, hkv, hd), torch.float8_e4m3fn).contiguous(),
        _kv_for_pool(value, torch.float8_e4m3fn).contiguous(),
        batch, append_pos, expected, indices, indptr,
        torch.full((requests,), page, device="cuda", dtype=torch.int32), kv_layout="HND",
    )  # fmt: skip
    assert torch.equal(pool.view(torch.uint8), expected.view(torch.uint8))


@needs_sm103
def test_fused_lm_head_matches_stock_head():
    from types import SimpleNamespace

    vocab, hidden = 200064, 6144
    g = torch.Generator(device="cuda")
    g.manual_seed(5)
    lm_head = SimpleNamespace(
        weight=(torch.randn(vocab, hidden, device="cuda", generator=g) * 0.02).bfloat16()
    )
    assert fused_lmhead.logits(torch.randn(1, hidden, device="cuda").bfloat16(), lm_head) is None
    fp32_head = SimpleNamespace(weight=lm_head.weight, output_dtype=torch.float32)
    assert fused_lmhead.logits(torch.randn(8, hidden, device="cuda").bfloat16(), fp32_head) is None
    for rows in (2, 8, 56, 128):
        x = torch.randn(rows, hidden, device="cuda", generator=g).bfloat16()
        got = fused_lmhead.logits(x, lm_head)
        expected = torch.nn.functional.linear(x, lm_head.weight).float()
        assert got is not None and torch.equal(got.view(torch.int32), expected.view(torch.int32))


@needs_sm103
def test_forward_indices_match_stock():
    from tensorrt_llm._torch.models.modeling_dflash import dflash_paged_indices

    block, page, pages_per_slot = 8, 16, 4
    # Post-append lengths 16 and 17: a full last page and one row on a new page.
    num_ctx = torch.tensor([8, 9], dtype=torch.int64, device="cuda")
    batch_idx = torch.tensor([3, 1], dtype=torch.int64, device="cuda")
    query_positions = torch.arange(4 * block, dtype=torch.int64, device="cuda").view(2, 2 * block)[
        :, ::2
    ]
    got = forward_indices.forward_indices(
        num_ctx, batch_idx, query_positions, block, pages_per_slot, page, pdl_max_requests=7
    )
    expected = dflash_paged_indices(
        num_ctx, batch_idx, query_positions, block, pages_per_slot, page,
        torch.arange(block, dtype=torch.int32, device="cuda"),
    )  # fmt: skip
    assert got is not None and len(got) == len(expected) == 7
    for a, b in zip(got, expected):
        assert a.dtype == b.dtype and torch.equal(a, b)
    strided = torch.tensor([8, 99, 9, 99], dtype=torch.int64, device="cuda")[::2]
    assert (
        forward_indices.forward_indices(
            strided, batch_idx, query_positions, block, pages_per_slot, page
        )
        is None
    )


@needs_sm103
@pytest.mark.parametrize("width", [32772, 300])
@pytest.mark.parametrize("rows", [1, 3, 24])
def test_refresh_tables_match_stock_block_table(width, rows):
    g = torch.Generator(device="cuda")
    g.manual_seed(width + rows)
    pools, max_rows, divisor = 2, 25, 2
    offsets = torch.full((pools, max_rows, 2, width), -1, dtype=torch.int32, device="cuda")
    used = torch.randint(1, width + 1, (max_rows,), device="cuda", generator=g).tolist()
    used[1] = 0  # an empty row: extent 0
    for r, n in enumerate(used):
        offsets[1, r, :, :n] = torch.randint(
            0, 1 << 20, (n,), device="cuda", generator=g, dtype=torch.int32
        )
        # A released entry (-1) below the extent, as a sliding-window pool leaves.
        if n > 2:
            offsets[1, r, 0, n // 2] = -1
    expected_tables = torch.zeros(max_rows, width, dtype=torch.int32, device="cuda")
    expected_counts = torch.zeros(max_rows, dtype=torch.int64, device="cuda")
    decode_draft_block_table(offsets[1, :rows, 0], divisor, expected_tables, expected_counts)
    tables = torch.full_like(expected_tables, 7)
    counts = torch.full_like(expected_counts, 7)
    assert glue.refresh_tables(offsets, 1, rows, divisor, tables, counts)
    assert torch.equal(tables[:rows], expected_tables[:rows])
    assert torch.equal(counts[:rows], expected_counts[:rows])


@needs_sm103
@pytest.mark.parametrize("fused", [True, False])
def test_deferred_kv_rewind_replays_as_stock(fused):
    # MV2-EXCEPTION(unit-test): the step tail defers the rewind only while a decode graph is captured, so the deferred
    # path runs only under capture and replay.
    from types import SimpleNamespace

    g = torch.Generator(device="cuda")
    g.manual_seed(11)
    n, k = 5, 7
    step_tail = tail.DepSpecTail()
    amount = torch.zeros(n, dtype=torch.int32, device="cuda")
    kv = torch.zeros(n, dtype=torch.int32, device="cuda")
    counts = torch.ones(n, dtype=torch.int32, device="cuda")
    order = torch.randperm(n + 2, device="cuda", generator=g)[:n].to(torch.int32).contiguous()
    rows = torch.randint(0, 50, (n + 2, k + 1), device="cuda", generator=g, dtype=torch.int32)
    # An int64 accepted-token tensor is outside the fused launch's operands: the tail rewinds on its own.
    accepted = rows if fused else rows.long()
    next_draft = torch.randint(0, 50, (n, k), device="cuda", generator=g, dtype=torch.int32)
    worker = SimpleNamespace(_kv_rewind_amount=amount, _kv_rewind_nc=0, _kv_rewind_bs=n)
    attn_metadata = SimpleNamespace(kv_lens_cuda=kv)
    tail.post_tokens(rows, counts, order, next_draft, n, kv.clone(), amount)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert step_tail.apply_kv_rewind_after_draft(worker, attn_metadata, None)
        out = step_tail.prepare_next_new_tokens(worker, accepted, next_draft, order, n, counts)
    assert (out is not None) is fused
    for _ in range(3):
        counts.copy_(torch.randint(1, k + 2, (n,), device="cuda", generator=g, dtype=torch.int32))
        amount.copy_(1 - counts)
        kv0 = torch.randint(0, 20, (n,), device="cuda", generator=g, dtype=torch.int32)
        kv.copy_(kv0)
        graph.replay()
        assert torch.equal(kv, (kv0 - amount).clamp(min=0))
        if fused:
            expected = torch.concat(
                [rows[order.long(), counts.long() - 1].unsqueeze(1), next_draft], dim=1
            )
            assert torch.equal(out, expected)


@needs_sm103
@pytest.mark.parametrize(
    "group, rows", [(lmhead_tp.TP, lmhead_tp.MCAP), (16, lmhead_tp.WIDE_ROWS[16])]
)
def test_vocab_parallel_shard_gemm_matches_stock_head(group, rows):
    vocab, hidden = 200064, 6144
    g = torch.Generator(device="cuda")
    g.manual_seed(group)
    w = (torch.randn(vocab, hidden, device="cuda", generator=g) * 0.02).bfloat16()
    shard = vocab // group
    lt = lmhead_tp._Lt(w.device)
    cfgs = lmhead_tp._shard_cfgs(lt, w, w[:shard], group, rows)
    assert cfgs
    y = torch.empty(group * rows, shard, dtype=torch.bfloat16, device="cuda")
    for m in sorted(cfgs):
        # Row block b is rank b's m rows; the stock head multiplies them alone.
        xs = torch.randn(group * m, hidden, device="cuda", generator=g).bfloat16()
        stock = [torch.nn.functional.linear(xs[b * m : (b + 1) * m], w) for b in range(group)]
        for j in (0, group // 2, group - 1):
            lt.matmul(xs, w[j * shard : (j + 1) * shard], y[: group * m])
            for b in range(group):
                expected = stock[b][:, j * shard : (j + 1) * shard]
                assert torch.equal(
                    y[b * m : (b + 1) * m].view(torch.int16), expected.view(torch.int16)
                ), (m, cfgs[m], j, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_discarded_pull_finishes_before_the_output_is_reused(monkeypatch):
    # A per-position pull still writing a head output on its side stream when the step fails.
    dest = torch.zeros(1 << 20, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        torch.cuda._sleep(200_000_000)
        dest.fill_(1.0)
        pulled = torch.cuda.Event()
        pulled.record(side)
    monkeypatch.setitem(lmhead_tp._PENDING, dest.data_ptr(), [pulled])
    shards_key = object()
    monkeypatch.setitem(lmhead_tp._SHARDS, shards_key, ("state", 8, 7))
    lmhead_tp.discard_handoffs()
    assert not lmhead_tp._PENDING and not lmhead_tp._SHARDS
    # The memory's next user writes it on the current stream, after the pull.
    dest.fill_(2.0)
    torch.cuda.synchronize()
    assert bool((dest == 2.0).all())


# -- drafter later-key merge and windowed decode -----------------------------------------------------------------------

HQ, HKV, HD, PAGE = 64, 4, 128, 32
#: Every block the merges take: DSpark's 7 (its max_draft_len in every recipe) and 8.
BLOCKS = later_key_merge.BLOCKS
SCALE = HD**-0.5
WINDOW = (4095, 4095)


def _bits_equal(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _merge_operands(batch, blk, seed):
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    query = torch.randn(batch, blk, HQ, HD, device="cuda", generator=g).bfloat16()
    key = torch.randn(batch, blk, HKV, HD, device="cuda", generator=g).bfloat16()
    qkv = torch.randn(batch * blk, (HQ + 2 * HKV) * HD, device="cuda", generator=g).bfloat16()
    value = qkv[:, (HQ + HKV) * HD :].reshape(batch, blk, HKV, HD)
    out = (torch.randn(batch * blk, HQ, HD, device="cuda", generator=g) * 0.05).bfloat16()
    lse_log2 = torch.randn(batch * blk, HQ, device="cuda", generator=g) * 3.0 + 2.0
    return out, lse_log2, query, key, value


def _float64_merge(out, lse_log2, query, key, value, window_right):
    """The causal output `out` merged with the later keys j < k <= j + window_right, in float64."""
    batch, blk = query.shape[:2]
    q = query.double()
    k = key.double().repeat_interleave(HQ // HKV, dim=2)
    v = value.double().repeat_interleave(HQ // HKV, dim=2)
    logits = torch.einsum("bjhd,bkhd->bjhk", q, k) * SCALE
    j = torch.arange(blk, device="cuda")[:, None]
    distance = torch.arange(blk, device="cuda")[None, :] - j
    later = (distance > 0) & (distance <= window_right)
    logits = logits.masked_fill(~later[None, :, None, :], float("-inf"))
    later_lse = torch.logsumexp(logits, -1)
    probs = torch.nan_to_num(torch.softmax(logits, -1))
    later_out = torch.einsum("bjhk,bkhd->bjhd", probs, v)
    causal_lse = lse_log2.double().view(batch, blk, HQ) * torch.log(
        torch.tensor(2.0, dtype=torch.float64)
    )
    weight = torch.where(
        torch.isfinite(later_lse),
        torch.sigmoid(later_lse - causal_lse),
        torch.zeros_like(later_lse),
    )[..., None]
    merged = (1 - weight) * out.double().view(batch, blk, HQ, HD) + weight * later_out
    return merged.reshape(batch * blk, HQ, HD)


@needs_sm103
@pytest.mark.parametrize("blk", BLOCKS)
@pytest.mark.parametrize("batch", [1, 24])
@pytest.mark.parametrize("window_right", [3, 4095])
def test_later_key_merge_matches_float64_and_widens_fp8_keys(blk, batch, window_right):
    out, lse_log2, query, key, value = _merge_operands(
        batch, blk, 11 * batch + window_right + 1000 * (8 - blk)
    )
    merged = out.clone()
    assert later_key_merge.merge_later_keys(
        merged, lse_log2, query, key, value, SCALE, window_right, pdl_max_requests=0
    )
    expected = _float64_merge(out, lse_log2, query, key, value, window_right)
    torch.testing.assert_close(merged.double(), expected, atol=2e-2, rtol=2e-2)

    key8 = _kv_for_pool(key, torch.float8_e4m3fn)
    value8 = _kv_for_pool(value, torch.float8_e4m3fn)
    from_fp8 = out.clone()
    assert later_key_merge.merge_later_keys(
        from_fp8, lse_log2, query, key8, value8, SCALE, window_right, pdl_max_requests=0
    )
    widened = out.clone()
    assert later_key_merge.merge_later_keys(
        widened, lse_log2, query, key8.bfloat16(), value8.bfloat16(), SCALE, window_right,
        pdl_max_requests=0,
    )  # fmt: skip
    assert _bits_equal(from_fp8, widened)


@needs_sm103
@pytest.mark.parametrize("blk", BLOCKS)
@pytest.mark.parametrize("batch", range(1, 25))
def test_later_key_merge_matches_stock_merge(blk, batch):
    """The drafter's merge at its window (4095) against the stock eager merge it replaces and a float64 merge: both
    round the same merge to bf16, so they agree within bf16 rounding."""
    from tensorrt_llm._torch.models.modeling_dflash import dflash_merge_future_block_attention

    out, lse_log2, query, key, value = _merge_operands(batch, blk, 5 * batch + 1000 * blk)
    merged = out.clone()
    assert later_key_merge.merge_later_keys(
        merged, lse_log2, query, key, value, SCALE, WINDOW[1], pdl_max_requests=7
    )
    lse = lse_log2 * torch.log(torch.tensor(2.0)).item()
    stock = dflash_merge_future_block_attention(out, lse, query, key, value, SCALE, WINDOW[1])
    torch.testing.assert_close(merged.float(), stock.float(), atol=2e-2, rtol=2e-2)
    expected = _float64_merge(out, lse_log2, query, key, value, WINDOW[1])
    torch.testing.assert_close(merged.double(), expected, atol=2e-2, rtol=2e-2)


@needs_sm103
@pytest.mark.parametrize("blk", BLOCKS)
@pytest.mark.parametrize("batch", [7, 8])
def test_later_key_merge_on_fp8_block_matches_stock_merge(blk, batch):
    from tensorrt_llm._torch.models.modeling_dflash import dflash_merge_future_block_attention

    out, lse_log2, query, key, value = _merge_operands(batch, blk, 3 * batch + 1000 * (8 - blk))
    key8 = _kv_for_pool(key, torch.float8_e4m3fn)
    value8 = _kv_for_pool(value, torch.float8_e4m3fn)
    window_right = 3
    merged = out.clone()
    assert later_key_merge.merge_later_keys(
        merged, lse_log2, query, key8, value8, SCALE, window_right, pdl_max_requests=7
    )
    lse = lse_log2.view(batch * blk, HQ) * torch.log(torch.tensor(2.0)).item()
    expected = dflash_merge_future_block_attention(
        out, lse, query, key8, value8, SCALE, window_right
    )
    torch.testing.assert_close(merged.float(), expected.float(), atol=2e-2, rtol=2e-2)


class _Drafter:
    """The drafter attributes `decode_merge` reads: the trtllm-gen workspace, counters and SM count."""

    def __init__(self):
        self._dflash_trtllm_gen_workspace = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")
        self._dflash_trtllm_gen_counters = torch.zeros(1 << 16, dtype=torch.uint8, device="cuda")
        self._dflash_trtllm_gen_sm_count = torch.cuda.get_device_properties(0).multi_processor_count


def _decode_operands(batch, blk, cache_dtype, seed):
    """A layer cache holding each request's context, then its block K / V (in the pool's dtype) at the last `blk`
    positions; the block K / V are returned in bf16, as the drafter hands them to the hook."""
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    cached = torch.randint(1, 3 * WINDOW[0], (batch,), device="cuda", generator=g).tolist()
    pages_per = -(-(max(cached) + blk) // PAGE)
    pages = batch * pages_per + 3
    cache = torch.randn(pages, 2, HKV, PAGE, HD, device="cuda", generator=g).bfloat16()
    tables = torch.randperm(pages, device="cuda", generator=g)[: batch * pages_per].int()
    tables = tables.view(batch, pages_per).contiguous()
    query = (torch.randn(batch, blk, HQ, HD, device="cuda", generator=g) * 2).bfloat16()
    key = (torch.randn(batch, blk, HKV, HD, device="cuda", generator=g) * 2).bfloat16()
    qkv = torch.randn(batch * blk, (HQ + 2 * HKV) * HD, device="cuda", generator=g).bfloat16()
    value = qkv[:, (HQ + HKV) * HD :].reshape(batch, blk, HKV, HD)
    cache = _kv_for_pool(cache, cache_dtype)
    pool_key, pool_value = (
        _kv_for_pool(key, cache_dtype),
        _kv_for_pool(value, cache_dtype),
    )
    for b, c in enumerate(cached):
        pos = torch.arange(c, c + blk, device="cuda")
        page_ids = tables[b, pos // PAGE].long()
        for h in range(HKV):
            cache[page_ids, 0, h, pos % PAGE] = pool_key[b, :, h]
            cache[page_ids, 1, h, pos % PAGE] = pool_value[b, :, h]
    seq_lens = torch.tensor([c + blk for c in cached], dtype=torch.int32, device="cuda")
    return query, key, value, cache, tables, seq_lens, pages_per * PAGE


def _bind_native_ops():
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        native_ops,
    )

    decode_merge.bind(native_ops)


@needs_sm103
@pytest.mark.parametrize("blk", BLOCKS)
@pytest.mark.parametrize(
    "cache_dtype, batch, pdl_max_requests",
    [
        (torch.float8_e4m3fn, 1, 7),
        (torch.float8_e4m3fn, 7, 7),
        (torch.float8_e4m3fn, 24, 7),
        (torch.bfloat16, 24, 0),
    ],
)
def test_decode_merge_matches_decode_with_lse_and_merge(blk, cache_dtype, batch, pdl_max_requests):
    import flashinfer.decode

    _bind_native_ops()
    drafter = _Drafter()
    query, key, value, cache, tables, seq_lens, max_seq_len = _decode_operands(
        batch, blk, cache_dtype, 100 * batch + pdl_max_requests + 1000 * (8 - blk)
    )
    pdl = batch <= pdl_max_requests
    expected = torch.empty(batch * blk, HQ, HD, dtype=torch.bfloat16, device="cuda")
    _, lse_log2 = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
        query=query.view(-1, HQ, HD), kv_cache=(cache[:, 0], cache[:, 1]),
        workspace_buffer=drafter._dflash_trtllm_gen_workspace, block_tables=tables, seq_lens=seq_lens,
        max_seq_len=max_seq_len, bmm1_scale=SCALE, bmm2_scale=1.0, window_left=WINDOW[0], out=expected,
        sinks=None, enable_pdl=pdl, kv_layout="HND", backend="trtllm-gen", q_len_per_req=blk, max_q_len=None,
        cum_seq_lens_q=None, kv_cache_sf=None, uses_shared_paged_kv_idx=True, bmm1_scale_log2=None,
        return_lse=True, multi_ctas_kv_counter_buffer=drafter._dflash_trtllm_gen_counters,
    )  # fmt: skip
    later_key_merge.launch(
        expected, lse_log2, query, key, value, SCALE, WINDOW[1], pdl=pdl, from_stats=False
    )
    out = torch.full_like(expected, float("nan"))
    assert decode_merge.decode_merge(
        query, key, value, cache, tables, seq_lens, max_seq_len, WINDOW, out,
        draft_model=drafter, pdl_max_requests=pdl_max_requests,
    )  # fmt: skip
    assert _bits_equal(out, expected)
