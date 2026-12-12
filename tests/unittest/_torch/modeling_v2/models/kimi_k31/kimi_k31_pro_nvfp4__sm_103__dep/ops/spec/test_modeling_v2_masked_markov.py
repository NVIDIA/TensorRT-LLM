# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify sampled tokens, all FP32 proposal words, independent torch parity, and worker dispatch."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.modeling import (
    K31Nvfp4DepDSparkWorker,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.spec.masked_markov import (
    dep24_masked_markov,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.tp_markov_sampled_chain import (
    markov_sampled_chain_torch_reference,
)
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

__extra_import_path__ = ["../../.."]
from _k31_utils import on_sm  # noqa: E402

pytestmark = on_sm(103)


@pytest.mark.parametrize("cell", dep24_masked_markov.CELLS, ids=lambda c: c.why)
def test_dep24_masked_markov(cell):
    batch, steps, vocab = cell.spec["rows"], 5, 24576
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(batch)
    logits = torch.randn((batch, steps, vocab), generator=rng, device=device)
    w1, w2 = (
        torch.randn((vocab, 64), generator=rng, device=device, dtype=torch.bfloat16)
        for _ in range(2)
    )
    slots = torch.arange(batch, device=device).flip([0])
    dummy = batch + 1
    if cell.spec["padded"]:
        slots[-1] = dummy
        logits[-1].fill_(float("nan"))
    anchors = torch.arange(batch, device=device, dtype=torch.int32)
    anchors[0] = -1
    seeds = torch.arange(batch, device=device, dtype=torch.int64)
    offsets = torch.arange(steps * batch, device=device, dtype=torch.int64).view(steps, batch)
    temperatures = torch.ones(batch, device=device)
    temperatures[::3] = 0
    ref = torch.empty(batch + 2, steps, vocab, device=device)
    probs = torch.empty_like(ref)
    args = (logits, anchors, w1, w2, temperatures, seeds, offsets)
    original = logits.view(torch.int32).clone()

    dep24_masked_markov.is_valid(*args, probs, slots, dummy)

    def reference():
        ref.fill_(-3)
        return dep24_masked_markov.reference(*args, ref, slots, dummy)

    probs.fill_(-3)
    result = dep24_masked_markov(*args, probs, slots, dummy)
    assert torch.equal(result, reference())
    assert torch.equal(probs.view(torch.int32), ref.view(torch.int32))

    # Independent pure-PyTorch reference check on live rows (tokens exact, proposals close in FP32).
    torch_probs = torch.full_like(ref, -3.0)
    masked_logits = logits.masked_fill((slots == dummy)[:, None, None], 0.0)
    torch_tokens = markov_sampled_chain_torch_reference(
        masked_logits, anchors, w1, w2, temperatures, seeds, offsets, torch_probs, slots
    )
    live = slots != dummy
    live_slots = slots[live].to(torch.int64)
    assert torch.equal(result[live], torch_tokens[live])
    torch.testing.assert_close(probs[live_slots], torch_probs[live_slots], atol=1e-6, rtol=1e-5)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = dep24_masked_markov(*args, probs, slots, dummy)
    for _ in range(2):
        seeds.add_(379)
        offsets.add_(1 << 32)
        probs.fill_(-3)
        graph.replay()
        assert torch.equal(result, reference())
        assert torch.equal(probs.view(torch.int32), ref.view(torch.int32))
    assert torch.equal(logits.view(torch.int32), original)


def test_dep24_masked_markov_multi_dummy_isolation_and_is_valid():
    batch, steps, vocab = 24, 5, 4096
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(2026)
    logits = torch.randn((batch, steps, vocab), generator=rng, device=device)
    w1, w2 = (
        torch.randn((vocab, 64), generator=rng, device=device, dtype=torch.bfloat16)
        for _ in range(2)
    )
    dummy = batch + 1
    slots = torch.arange(batch, device=device, dtype=torch.int64)
    # Three padding requests sharing dummy_slot with NaN / +inf / -inf base logits.
    slots[-3:] = dummy
    logits[-3].fill_(float("nan"))
    logits[-2].fill_(float("inf"))
    logits[-1].fill_(float("-inf"))
    anchors = torch.arange(batch, device=device, dtype=torch.int32)
    seeds = torch.arange(batch, device=device, dtype=torch.int64)
    offsets = torch.arange(steps * batch, device=device, dtype=torch.int64).view(steps, batch)
    temperatures = torch.ones(batch, device=device)
    temperatures[::4] = 0
    probs = torch.full((dummy + 1, steps, vocab), -3.0, device=device)
    ref = torch.full_like(probs, -3.0)

    dep24_masked_markov.is_valid(
        logits, anchors, w1, w2, temperatures, seeds, offsets, probs, slots, dummy
    )
    got_tokens = dep24_masked_markov(
        logits, anchors, w1, w2, temperatures, seeds, offsets, probs, slots, dummy
    )
    ref_tokens = dep24_masked_markov.reference(
        logits, anchors, w1, w2, temperatures, seeds, offsets, ref, slots, dummy
    )
    live = slots != dummy
    live_slots = slots[live]
    assert torch.equal(got_tokens, ref_tokens)
    assert torch.equal(probs[live_slots].view(torch.int32), ref[live_slots].view(torch.int32))
    # Untouched unused row stays at sentinel -3.
    assert (probs[batch] == -3.0).all()

    # Undersized proposal width must fail both is_valid and launcher checks.
    bad_probs = torch.empty((dummy + 1, steps, vocab - 1), device=device)
    with pytest.raises(AssertionError):
        dep24_masked_markov.is_valid(
            logits, anchors, w1, w2, temperatures, seeds, offsets, bad_probs, slots, dummy
        )
    with pytest.raises(AssertionError):
        dep24_masked_markov(
            logits, anchors, w1, w2, temperatures, seeds, offsets, bad_probs, slots, dummy
        )

    # Out-of-range slot must fail is_valid outside capture.
    bad_slots = slots.clone()
    bad_slots[0] = dummy + 1
    with pytest.raises(AssertionError):
        dep24_masked_markov.is_valid(
            logits, anchors, w1, w2, temperatures, seeds, offsets, probs, bad_slots, dummy
        )


def test_dep24_worker_sample_block_draft_tokens_full_vocab():
    """Exercise K31Nvfp4DepDSparkWorker._sample_block_draft_tokens at production 163840x512 shape."""
    batch, steps, vocab, rank = 23, 5, 163840, 512
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(11237)
    gen_logits = torch.randn((batch, steps, vocab), generator=rng, device=device)
    gen_logits[-1].fill_(float("nan"))
    w1 = torch.randn((vocab, rank), generator=rng, device=device, dtype=torch.bfloat16)
    w2 = torch.randn((vocab, rank), generator=rng, device=device, dtype=torch.bfloat16)
    dummy = batch
    slots = torch.arange(batch, device=device, dtype=torch.int64)
    slots[-1] = dummy
    temps = torch.ones(batch, device=device, dtype=torch.float32)
    temps[0] = 0.0
    seeds = torch.arange(batch, device=device, dtype=torch.int64)
    offsets_1d = torch.arange(batch * steps, device=device, dtype=torch.int64)
    anchors = torch.arange(batch, device=device, dtype=torch.int32)
    probs = torch.full((dummy + 1, steps, vocab), -3.0, device=device, dtype=torch.float32)
    ref_probs = torch.full_like(probs, -3.0)

    worker = object.__new__(K31Nvfp4DepDSparkWorker)
    worker._dep24_masked_markov = True
    worker._draft_sampling_params = lambda spec_metadata, start, end: (temps,)
    worker._rng_state_per_request = lambda spec_metadata, start, end, repeat, slot: (
        None,
        offsets_1d,
    )
    draft_model = SimpleNamespace(
        has_markov_head=True,
        lilicorr=None,
        has_candidate_selector=False,
        markov_w1=w1,
        markov_w2=w2,
    )
    spec_metadata = SimpleNamespace(
        wants_advanced_draft_sampling=True,
        advanced_sampling_mode=AdvancedSamplingMode.NO_TOPK_NO_TOPP,
        draft_probs=probs,
        batch_slot_ids=slots,
        dummy_slot_row=dummy,
        request_seeds=seeds,
        rng_draft_slot=lambda idx: idx,
        draft_probs_last_dim=0,
    )
    tokens, width = worker._sample_block_draft_tokens(
        draft_model,
        gen_logits,
        None,
        {"first_prev_tokens": anchors},
        spec_metadata,
        num_contexts=0,
        batch_size=batch,
    )
    assert width == vocab
    assert spec_metadata.draft_probs_last_dim == vocab
    ref_tokens = dep24_masked_markov.reference(
        gen_logits,
        anchors,
        w1,
        w2,
        temps,
        seeds,
        offsets_1d.view(batch, steps).t().contiguous(),
        ref_probs,
        slots,
        dummy,
    )
    assert torch.equal(tokens, ref_tokens)
    assert torch.equal(probs.view(torch.int32), ref_probs.view(torch.int32))
