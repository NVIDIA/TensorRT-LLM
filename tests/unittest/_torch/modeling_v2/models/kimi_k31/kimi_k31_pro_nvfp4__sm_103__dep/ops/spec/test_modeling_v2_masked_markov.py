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
    torch.testing.assert_close(probs, ref, atol=1e-6, rtol=1e-5)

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
        torch.testing.assert_close(probs, ref, atol=1e-6, rtol=1e-5)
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
    torch.testing.assert_close(probs[live_slots], ref[live_slots], atol=1e-6, rtol=1e-5)
    # Untouched unused row stays at sentinel -3.
    assert (probs[batch - 3 : dummy] == -3.0).all()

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


def test_prewarm_dep_markov_covers_b32_and_partial_batches_without_fused_verify(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep import (
        modeling as dep_modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels.spec import (
        masked_markov as mm_kernel,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        jit_prewarm,
    )

    called = []
    monkeypatch.setattr(dep_modeling, "disagg_role", lambda: "generation")
    monkeypatch.setattr(
        jit_prewarm, "prewarm_dep_markov", lambda mbs: called.append(("markov", mbs))
    )
    monkeypatch.setattr(
        jit_prewarm, "prewarm_dep24_verify", lambda mbs: called.append(("verify", mbs))
    )
    worker = object.__new__(K31Nvfp4DepDSparkWorker)
    worker._dep24_masked_markov = True
    worker._k31_fused_verify = False
    worker.spec_config = SimpleNamespace(
        use_rejection_sampling=True, rejection_sample_method="default"
    )
    model_stub = SimpleNamespace(
        model_config=SimpleNamespace(
            mapping=SimpleNamespace(has_pp=lambda: False, tp_size=28),
            max_batch_size=32,
        ),
        spec_worker=worker,
        model=SimpleNamespace(
            layers=[],
            post_load_weights=lambda: None,
            _hidden_size=7168,
            _use_k31_adp_vocab=False,
        ),
    )
    dep_modeling.ModelingV2KimiK31ProNvfp4Sm103Dep.post_load_weights(model_stub)
    assert called == [("markov", 32)]
    monkeypatch.undo()

    jit_prewarm.prewarm_dep_markov(32)
    # Verify both full B=32 (FIXED_CHUNK=20480, maxnreg=128) and partial B=23,24,29,31
    # (FIXED_CHUNK=0, maxnreg=80) hit prewarmed Triton cache entries with zero new compiles.
    dev = torch.cuda.current_device()
    before_cache = len(mm_kernel._masked_markov_local.device_caches[dev][0])
    for batch, dummy in ((32, 32), (32, 33), (23, 32), (24, 32), (29, 33), (31, 32)):
        device = torch.device("cuda")
        vocab, steps, rank = 163840, 5, 512
        logits = torch.zeros((batch, steps, vocab), device=device, dtype=torch.float32)
        w1 = torch.zeros((vocab, rank), device=device, dtype=torch.bfloat16)
        w2 = torch.zeros((vocab, rank), device=device, dtype=torch.bfloat16)
        anchors = torch.zeros(batch, device=device, dtype=torch.int32)
        temps = torch.ones(batch, device=device, dtype=torch.float32)
        seeds = torch.zeros(batch, device=device, dtype=torch.int64)
        offsets = torch.zeros((steps, batch), device=device, dtype=torch.int64)
        slots = torch.arange(batch, device=device, dtype=torch.int64)
        probs = torch.empty((dummy + 1, steps, vocab), device=device, dtype=torch.float32)
        dep24_masked_markov(logits, anchors, w1, w2, temps, seeds, offsets, probs, slots, dummy)
    after_cache = len(mm_kernel._masked_markov_local.device_caches[dev][0])
    assert after_cache == before_cache, f"unexpected late compiles: {after_cache - before_cache}"
