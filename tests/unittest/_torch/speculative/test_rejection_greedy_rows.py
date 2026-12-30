# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Greedy requests of a mixed batch on the one-model rejection path.

A batch that holds a sampled request verifies all of its generation requests by rejection
sampling. The target distribution of a greedy request is the one-hot of its argmax, with the
lowest index on ties. So acceptance must give a greedy request the tokens of strict acceptance.

A batch with only greedy requests writes no proposal row. A greedy request can thus reach a mixed
batch with a row that the draft sampler never wrote. ``prepare_rejection_sampling_buffers``
zero-fills the slot buffer. Each case allocates the buffer over a freed block of -0.5 values,
which uninitialized memory can hold. Token-level rejection accepts any draft whose proposal value
is negative.
"""

import gc
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.speculative import interface
from tensorrt_llm._torch.speculative.interface import (
    OneModelSamplingParams,
    SpecMetadata,
    SpecWorkerBase,
)
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

K = 4  # draft length
V = 4096  # vocabulary size
MAX_REQUESTS = 8
PEAK = 20.0  # far above the background logits, which have a standard deviation of 2
STALE = -0.5
CONTEXT_SLOT = 3  # the sampled context request
GREEDY_SLOTS = [5, 0, 6]  # the greedy generation requests
TRIALS = 4  # RNG states per case


class _Worker(SpecWorkerBase):
    mapping = None  # one rank: the draft logits are not sharded

    @property
    def max_draft_len(self) -> int:
        return K

    def _forward_impl(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError


def _params(temperature: float, top_p: float | None) -> OneModelSamplingParams:
    config = SimpleNamespace(
        temperature=temperature, top_k=None, top_p=top_p, min_p=None, seed=None
    )
    return OneModelSamplingParams._normalize(SimpleNamespace(sampling_config=config))


def _cuda(values: list, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype, device="cuda")


def _greedy_requests(gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Target logits ``[3, K + 1, V]`` and drafts ``[3, K]`` of three greedy requests.

    Strict acceptance takes 1, 3 and K + 1 tokens from them.
    """
    logits = torch.randn(3, K + 1, V, generator=gen) * 2
    near = torch.nextafter(torch.tensor(PEAK), torch.tensor(0.0)).item()
    drafts = torch.tensor([[9, 11, 12, 13], [21, 22, 23, 24], [31, 32, 33, 34]], dtype=torch.int32)
    # Draft 0 is the higher index of an exact tie.
    logits[0, 0, [7, 9]] = PEAK
    # Drafts 0 and 1 are the maxima. Draft 2 is one ulp below the maximum.
    logits[1, 0, 21] = logits[1, 1, 22] = logits[1, 2, 30] = PEAK
    logits[1, 2, 23] = near
    # Each draft is the maximum, one ulp above a token of a lower index. The bonus row is the same.
    for row, (top, runner_up) in enumerate([(31, 1), (32, 2), (33, 3), (34, 4), (40, 5)]):
        logits[2, row, top] = PEAK
        logits[2, row, runner_up] = near
    return logits, drafts


def _strict(target: torch.Tensor, drafts: list[int]) -> tuple[list[int], int]:
    """Tokens and count of strict acceptance against the argmax (the lowest index on ties)."""
    tokens = target.argmax(-1).tolist()
    n = 0
    while n < K and drafts[n] == tokens[n]:
        n += 1
    return tokens[: n + 1], n + 1


def _allocate_over_a_stale_block(spec: SpecMetadata) -> int:
    """Allocate the slot buffer where a freed block of STALE values was; return its nonzero count."""
    # Collect the garbage of earlier cases first. A buffer that the collector frees between the
    # two allocations could take the second one.
    gc.collect()
    stale = torch.full((MAX_REQUESTS + 1, K, V), STALE, device="cuda")
    address = stale.data_ptr()
    del stale
    spec.prepare_rejection_sampling_buffers()
    assert spec.draft_probs.data_ptr() == address, "the slot buffer is not on the stale block"
    return int(torch.count_nonzero(spec.draft_probs))


@pytest.mark.parametrize("slot_rows", ["fresh", "stale_onehot_at_target", "never_written"])
@pytest.mark.parametrize("method", ["standard", "block"])
def test_a_greedy_request_gets_the_tokens_of_strict_acceptance(
    method: str, slot_rows: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The greedy requests of a mixed batch get the tokens of strict acceptance.

    Their proposal rows come from the draft sampler of a mixed batch (fresh), hold one-hots at the
    target maxima (stale), or hold what the allocation left (never written). Block verification
    accepts no draft against a zero row. There it can emit fewer tokens, but only tokens of the
    argmax chain.
    """
    gen = torch.Generator().manual_seed(0)
    greedy, sampled = _params(0.0, None), _params(0.6, 0.95)
    target, drafts = _greedy_requests(gen)
    refs = [_strict(target[r], drafts[r].tolist()) for r in range(len(GREEDY_SLOTS))]
    assert [n for _, n in refs] == [1, 3, K + 1]
    logits = torch.cat([torch.randn(1, V, generator=gen) * 2, target.reshape(-1, V)]).cuda()
    drafts = drafts.cuda()
    num_gens = len(GREEDY_SLOTS)

    spec = SpecMetadata(
        max_num_requests=MAX_REQUESTS,
        max_draft_len=K,
        max_total_draft_tokens=K,
        runtime_draft_len=K,
        use_rejection_sampling=True,
        is_all_greedy_sample=False,
        rejection_sample_method=method,
        advanced_sampling_mode=AdvancedSamplingMode.FULL,
        vocab_size=V,
        draft_vocab_size=V,
    )
    nonzero_at_allocation = _allocate_over_a_stale_block(spec)
    worker = _Worker()

    if slot_rows == "fresh":
        # The draft steps of the previous mixed batch: each step writes one row per request.
        spec.batch_slot_ids[:num_gens] = _cuda(GREEDY_SLOTS, torch.long)
        spec.request_temperatures = _cuda([greedy.temperature] * num_gens, torch.float32)
        spec.request_top_ks = _cuda([greedy.top_k] * num_gens, torch.int32)
        spec.request_top_ps = _cuda([greedy.top_p] * num_gens, torch.float32)
        spec.request_min_ps = _cuda([greedy.min_p] * num_gens, torch.float32)
        spec.request_seeds = _cuda([1] * num_gens, torch.int64)
        spec.request_offsets = _cuda([0] * num_gens, torch.int64)
        for step in range(K):
            draft_logits = torch.randn(num_gens, V, generator=gen) * 2
            draft_logits[torch.arange(num_gens), drafts[:, step].long().cpu()] = PEAK
            tokens = worker.sample_draft_tokens(
                draft_logits.cuda(), spec, num_gens, draft_step=step
            )
            assert torch.equal(tokens, drafts[:, step])
        one_hots = torch.nn.functional.one_hot(drafts.long(), V).float()
        assert torch.equal(spec.draft_probs[GREEDY_SLOTS], one_hots)
    elif slot_rows == "stale_onehot_at_target":
        maxima = target[:, :K].argmax(-1).cuda()
        spec.draft_probs[GREEDY_SLOTS] = torch.nn.functional.one_hot(maxima, V).float()

    # The verify batch: the sampled context request, then K + 1 rows per greedy request.
    rows = [sampled] + [greedy] * (num_gens * (K + 1))
    spec.temperatures = _cuda([p.temperature for p in rows], torch.float32)
    spec.top_ks = _cuda([p.top_k for p in rows], torch.int32)
    spec.top_ps = _cuda([p.top_p for p in rows], torch.float32)
    spec.min_ps = _cuda([p.min_p for p in rows], torch.float32)
    spec.batch_slot_ids[: num_gens + 1] = _cuda([CONTEXT_SLOT, *GREEDY_SLOTS], torch.long)

    ran = []
    standard, block = interface.rejection_sampling_one_model, worker._block_verify

    def _standard(*args, **kwargs):
        ran.append("standard")
        return standard(*args, **kwargs)

    def _block(*args, **kwargs):
        ran.append("block")
        return block(*args, **kwargs)

    monkeypatch.setattr(interface, "rejection_sampling_one_model", _standard)
    monkeypatch.setattr(worker, "_block_verify", _block)

    for trial in range(TRIALS):
        # Each trial gives the requests other offsets, so the verifier draws other uniforms.
        offsets = [trial * 4096 + r * 512 for r in range(num_gens + 1)]
        spec.request_seeds = _cuda([7] * (num_gens + 1), torch.int64)
        spec.request_offsets = _cuda(offsets, torch.int64)
        spec.seeds = _cuda([7] * len(rows), torch.int64)
        spec.offsets = _cuda([offsets[0]] + [0] * (len(rows) - 1), torch.int64)
        ran.clear()
        accepted, counts = worker._accept_draft_tokens(logits, drafts, 1, num_gens + 1, spec)
        assert ran == [method], "the batch did not take the rejection path"
        accepted, counts = accepted.tolist(), counts.tolist()
        assert counts[0] == 1
        for r, (want, want_n) in enumerate(refs):
            n = counts[1 + r]
            got = accepted[1 + r][:n]
            if method == "block" and slot_rows == "never_written":
                assert n <= want_n and got == want[:n], (trial, r, got, want)
            else:
                assert (got, n) == (want, want_n), (trial, r, got, want)
    assert nonzero_at_allocation == 0, "the slot buffer is not zero-filled"
