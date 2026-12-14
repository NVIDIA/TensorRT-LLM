# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The opt-in fused block verify of the DEP DSpark worker (``TRTLLM_K31_NV_DEP_FUSED_VERIFY``): its gate, its
fallback, and bit-identity with the engine's ``SpecWorkerBase._block_verify`` (accepted tokens, accepted counts and
the log-weights the seeded sampler draws the emitted token from)."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.speculative.interface import SpecWorkerBase
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

_PKG = "tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep"
ebv = import_module("tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.exact_block_verify")
_MD = SimpleNamespace(advanced_sampling_mode=AdvancedSamplingMode.NO_TOPK_NO_TOPP)
_GPU = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


def _inputs(batch, drafts, vocab, device, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    target = torch.softmax(
        torch.randn(batch, drafts + 1, vocab, generator=g, device=device) * 2, -1
    )
    draft = torch.softmax(
        torch.log(target[:, :drafts])
        + torch.randn(batch, drafts, vocab, generator=g, device=device) * 0.5,
        -1,
    )
    tokens = (
        torch.multinomial(draft.reshape(-1, vocab), 1, generator=g)
        .view(batch, drafts)
        .to(torch.int32)
    )
    seeds = torch.randint(
        -(1 << 62), 1 << 62, (batch,), generator=g, device=device, dtype=torch.int64
    )
    offsets = torch.randint(0, 1 << 40, (batch,), generator=g, device=device, dtype=torch.int64)
    return tokens, draft.contiguous(), target.contiguous(), seeds, offsets


@pytest.mark.cpu_only
def test_serves_and_fallback():
    nvm = import_module(f"{_PKG}.modeling")
    tokens, draft, target, seeds, offsets = _inputs(3, 4, 64, "cpu")
    assert not ebv.serves(tokens, draft, target, seeds, offsets)  # CPU tensors: the torch path
    worker = nvm.K31Nvfp4DepDSparkWorker.__new__(nvm.K31Nvfp4DepDSparkWorker)
    nn.Module.__init__(worker)
    worker._k31_fused_verify = True
    worker._k31_fused_verify_logged = False
    # A deterministic stand-in for the seeded sampler (flashinfer needs a GPU).
    worker._sample_from_logits = lambda mode, logits, *a, **k: logits.argmax(-1)
    got = worker._block_verify(_MD, tokens, draft, target, seeds, offsets)
    want = SpecWorkerBase._block_verify(worker, _MD, tokens, draft, target, seeds, offsets)
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    assert not worker._k31_fused_verify_logged


class _Rec:
    def __init__(self):
        self.logits = []

    def _sample_from_logits(self, mode, logits, temps, tk, tp, mp, *, seed=None, offset=None):
        self.logits.append(logits.clone())
        return SpecWorkerBase._sample_from_logits(
            mode, logits, temps, tk, tp, mp, seed=seed, offset=offset
        )

    _unfiltered_sampling_params = staticmethod(SpecWorkerBase._unfiltered_sampling_params)


def _bits(t):
    return t.view(torch.int32) if t.dtype == torch.float32 else t


@pytest.mark.skipif(not _GPU, reason="needs GB300")
@pytest.mark.parametrize("batch,drafts", [(1, 6), (4, 5), (8, 6), (12, 7)])
def test_bit_identical(batch, drafts):
    for seed in range(3):
        tokens, draft, target, seeds, offsets = _inputs(batch, drafts, 163840, "cuda", seed)
        if seed == 1:
            draft[0, drafts - 1, 3] = -1.0  # a proposal row that is not a distribution
        base, fused = _Rec(), _Rec()
        want = SpecWorkerBase._block_verify(base, _MD, tokens, draft, target, seeds, offsets)
        got = ebv.dep_block_verify(fused, _MD, tokens, draft, target, seeds, offsets)
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
        a, b = base.logits[0], fused.logits[0]
        assert torch.equal(torch.isnan(a), torch.isnan(b))
        assert torch.equal(_bits(a)[~torch.isnan(a)], _bits(b)[~torch.isnan(b)])


@pytest.mark.skipif(not _GPU, reason="needs GB300")
@pytest.mark.parametrize("batch", [5, 6, 8, 12, 16, 20, 32, 34, 36])
def test_verify_partial_sums_graph(batch):
    from tensorrt_llm._torch.speculative.block_verification import block_acceptance_thresholds

    drafts, vocab = 5, 163840
    wide_k5 = 34 <= batch <= 36
    if not ebv._row_sum_slices(batch, drafts, vocab, torch.device("cuda"), wide_k5=wide_k5):
        pytest.skip("requires the qualified ATen row-reduction build and geometry")
    tokens, draft, target, seeds, offsets = _inputs(batch, drafts, vocab, "cuda", 23)

    # The production gather can leave leading strides larger than the logical row width.
    def padded(tensor):
        storage = tensor.new_empty((*tensor.shape[:-1], tensor.size(-1) + 1))
        return storage[..., 1:].copy_(tensor)

    tokens, draft, target = padded(tokens.long()), padded(draft), padded(target)
    logits = []

    def sample(values):
        logits.append(values)
        return SpecWorkerBase._sample_from_logits(
            _MD.advanced_sampling_mode,
            values,
            torch.ones_like(seeds, dtype=torch.float32),
            None,
            None,
            None,
            seed=seeds,
            offset=offsets,
        )

    def forward():
        return ebv.exact_block_verify(
            tokens, draft, target, seeds, offsets, sample, return_thresholds=True, wide_k5=wide_k5
        )

    forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward()
    captured_logits = logits.pop()
    distinct = min(batch, drafts + 1)
    for changed in (False, True):
        if changed:
            # Give each available row a different acceptance length at replay.
            for row in range(distinct):
                target[row, :drafts].copy_(draft[row])
                for j in range(row, drafts):
                    target[row, j].scatter_(0, tokens[row, j : j + 1], 0.0)
            if batch >= 10:
                draft[6, 1, 17] = float("nan")
                draft[7, 2, -1] = -1.0
                draft[8, 3, 0] = float("inf")
                draft[9, 4].zero_()
            offsets.add_(117)
        ref = _Rec()
        expect = SpecWorkerBase._block_verify(ref, _MD, tokens, draft, target, seeds, offsets)
        _, h = block_acceptance_thresholds(tokens, draft, target)
        eager = forward()
        eager_logits = logits.pop()
        graph.replay()
        for result, log_weights in ((eager, eager_logits), (captured, captured_logits)):
            assert torch.equal(result[0], expect[0])
            assert torch.equal(result[1], expect[1])
            assert torch.equal(_bits(result[2]), _bits(h))
            assert torch.equal(_bits(log_weights), _bits(ref.logits[0]))
            if changed:
                assert torch.equal(
                    result[1][:distinct], torch.arange(1, distinct + 1, device="cuda")
                )


@pytest.mark.skipif(not _GPU, reason="needs GB300")
def test_wide_verify_prewarm_loads_native_plans():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        jit_prewarm,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    plans = [ebv._row_sum_slices(b, 5, 163840, device, wide_k5=True) for b in (34, 35, 36)]
    if plans != [18, 18, 17]:
        pytest.skip("requires the qualified SM103 ATen reduction plans")

    functions = (ebv.kernels.residual_partials, ebv.kernels.accept_partials)

    def keys():
        return [frozenset(fn.device_caches[device.index][0]) for fn in functions]

    initial = keys()
    jit_prewarm.prewarm_dep24_verify(34)
    first = keys()
    jit_prewarm.prewarm_dep24_verify(35)
    assert keys() == first
    jit_prewarm.prewarm_dep24_verify(36)
    warm = keys()
    assert all(a and b.issubset(a) for a, b in zip(warm, first))
    if not any(initial):
        assert all(current and later - current for current, later in zip(first, warm))
    jit_prewarm.prewarm_dep24_verify(None)
    assert keys() == warm

    for batch, slices in zip((34, 35, 36), plans):
        tokens, draft, target, seed, offset = _inputs(batch, 5, 163840, device, batch)
        ebv._prepare_from_partials(tokens, draft, target, seed, offset, slices)
        assert keys() == warm

    assert not ebv._row_sum_slices(1, 5, 163840, device, wide_k5=True)
    assert not ebv._row_sum_slices(33, 5, 163840, device, wide_k5=True)
    assert not ebv._row_sum_slices(34, 4, 163840, device, wide_k5=True)
    assert not ebv._row_sum_slices(34, 5, 163840, device)
    assert all(a.issubset(b) for a, b in zip(initial, warm))
