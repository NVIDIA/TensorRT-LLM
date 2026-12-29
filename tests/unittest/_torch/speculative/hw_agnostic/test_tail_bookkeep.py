# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SpecMetadata.tail_bookkeep shortcuts must match the in-tree sampler tail bit for bit, and fail closed outside a
one-request decode-only batch. The samplers are deterministic stand-ins that record their inputs."""

import pytest
import torch

from tensorrt_llm._torch.speculative import interface
from tensorrt_llm._torch.speculative.interface import (
    _RNG_SLOT_SPAN,
    SpecMetadata,
    SpeculativeDecodingMode,
    SpecWorkerBase,
    tail_bookkeep_draft_len,
)
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

V = 64  # vocab
MAX_REQUESTS = 8
K = 4
# (temperature, top_k, top_p, min_p, seed): a uint64 seed (reinterpreted as negative).
PARAMS = (0.25, 3, 1.0, 0.2, (1 << 64) - 1)


class _Worker(SpecWorkerBase):
    """SpecWorkerBase without its constructor (which needs flashinfer): the state the sampler tail reads."""

    def _forward_impl(self, *args, **kwargs):  # pragma: no cover - never run
        raise NotImplementedError

    @property
    def max_draft_len(self) -> int:
        return K


def _worker(force_num_accepted_tokens: float = 0.0) -> _Worker:
    worker = object.__new__(_Worker)
    worker._d2t = None
    worker.force_num_accepted_tokens = force_num_accepted_tokens
    worker.mapping = None
    return worker


def _meta(k: int, on: bool) -> SpecMetadata:
    """A one-model DSpark metadata with rejection sampling (the advanced draft path) at draft length ``k``."""
    meta = SpecMetadata(
        max_num_requests=MAX_REQUESTS,
        max_draft_len=k,
        max_total_draft_tokens=k,
        spec_dec_mode=SpeculativeDecodingMode.DSPARK,
    )
    meta.runtime_draft_len = k
    meta.advanced_sampling_mode = AdvancedSamplingMode.NO_TOPK
    meta.use_rejection_sampling = True
    meta.vocab_size = V
    meta.draft_vocab_size = V
    meta.tail_bookkeep = on
    return meta


def _fill_like_populate(meta: SpecMetadata, params, offset: int) -> None:
    """CPU mirror of populate_sampling_params_for_one_model for one generation request; other rows hold junk."""
    temperature, top_k, top_p, min_p, seed = params
    seed = seed - (1 << 64) if seed >= (1 << 63) else seed
    k = meta.max_draft_len
    junk = torch.arange((k + 1) * MAX_REQUESTS)
    for name, value, dtype in (
        ("temperatures", temperature, torch.float32),
        ("top_ks", top_k, torch.int32),
        ("top_ps", top_p, torch.float32),
        ("min_ps", min_p, torch.float32),
        ("seeds", seed, torch.int64),
    ):
        per_token, per_request = (junk + 1000).to(dtype), (junk[:MAX_REQUESTS] + 2000).to(dtype)
        per_token[: k + 1], per_request[0] = value, value
        setattr(meta, name, per_token)
        setattr(meta, "request_" + name, per_request)
    meta.request_offsets = (junk[:MAX_REQUESTS] + 2000).to(torch.int64)
    meta.request_offsets[0] = offset
    meta.offsets = (junk + 3000).to(torch.int64)
    meta.offsets[: k + 1] = torch.tensor([offset + r * _RNG_SLOT_SPAN for r in range(k + 1)])
    meta.is_all_greedy_sample = False


class _Sampler:
    """A deterministic stand-in for the advanced samplers: records (a copy of) every tensor it is handed and returns
    the argmax as int32 tokens with softmax probs."""

    def __init__(self):
        self.seen = []
        self.rejections = []  # the inputs _fake_rejection gets

    def __call__(
        self, mode, logits, temperatures, top_ks, top_ps, min_ps, *, seed=None, offset=None
    ):
        self.seen.append(
            tuple(t.clone() for t in (temperatures, top_ks, top_ps, min_ps, seed, offset))
        )
        return logits.argmax(-1).to(torch.int32), torch.softmax(logits, dim=-1)


def _fake_rejection(draft_probs, draft_token_ids, target_probs, seed, offset, deterministic=False):
    """Return fresh int32 outputs with padding after the verifier token."""
    bonus = target_probs[:, 0].argmax(-1, keepdim=True).to(torch.int32)
    # Reject the first draft. Only the verifier token is valid.
    accepted = torch.cat([bonus, torch.full_like(draft_token_ids, -1)], dim=1)
    num = torch.ones_like(seed, dtype=torch.int32)
    return accepted, num


def _patch_samplers(monkeypatch) -> _Sampler:
    sampler = _Sampler()
    monkeypatch.setattr(SpecWorkerBase, "_sample_from_logits_with_probs", staticmethod(sampler))
    monkeypatch.setattr(
        SpecWorkerBase,
        "_compute_probs_from_logits",
        staticmethod(lambda mode, logits, t, k, p, m: torch.softmax(logits / t.unsqueeze(-1), -1)),
    )

    def rejection(draft_probs, draft_token_ids, target_probs, seed, offset, deterministic=False):
        sampler.rejections.append(
            tuple(t.clone() for t in (draft_probs, target_probs, seed, offset))
        )
        return _fake_rejection(
            draft_probs, draft_token_ids, target_probs, seed, offset, deterministic
        )

    monkeypatch.setattr(interface, "rejection_sampling_one_model", rejection)
    return sampler


def _assert_same(a, b) -> None:
    if isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_same(x, y)
    elif a is None:
        assert b is None
    else:
        assert a.dtype == b.dtype and a.shape == b.shape
        if a.dtype == torch.float32:
            a, b = (
                a.view(torch.int32),
                b.view(torch.int32),
            )  # bits, so -0.0 / NaN payloads count too
        assert torch.equal(a, b)


_BREAKS = {
    "flag_off": (lambda m: setattr(m, "tail_bookkeep", False), 0, 1),
    "tree": (lambda m: setattr(m, "is_spec_dec_tree", True), 0, 1),
    "wrong_dtype": (lambda m: setattr(m, "offsets", m.offsets.to(torch.int32)), 0, 1),
    "two_generations": (lambda m: None, 0, 2),
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("brk", list(_BREAKS))
def test_the_precondition_fails_closed(brk):
    meta = _meta(K, on=True)
    _fill_like_populate(meta, PARAMS, offset=0)
    assert tail_bookkeep_draft_len(meta, 0, 1) == K
    edit, num_contexts, batch_size = _BREAKS[brk]
    edit(meta)
    assert tail_bookkeep_draft_len(meta, num_contexts, batch_size) == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("real", [False, True])
def test_on_matches_off(monkeypatch: pytest.MonkeyPatch, real: bool) -> None:
    """The draft block (tokens + sampler inputs) and the rejection accept, with the flag on and off."""
    sampler = _patch_samplers(monkeypatch)
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(1, K, V, generator=g)
    v_logits = torch.randn(K + 1, V, generator=g)
    draft_tokens = torch.randint(0, V, (1, K), generator=g, dtype=torch.int32)
    draft_probs = torch.softmax(torch.randn(1, K, V, generator=g), -1)
    outs = {}
    for on in (False, True):
        meta = _meta(K, on)
        meta.real_draft_rows = torch.tensor([real])
        _fill_like_populate(meta, PARAMS, offset=96)
        tokens = _worker().sample_draft_tokens(logits, meta, 1, num_contexts=0)
        seen = sampler.seen[-1]
        accepted = _worker(force_num_accepted_tokens=2.0)._sample_and_accept_draft_tokens_rejection(
            v_logits, draft_tokens, draft_probs, 0, 1, meta
        )
        emitted, counts = accepted
        if real:
            assert counts.item() == 3
            assert torch.equal(emitted[:, 1:], draft_tokens)
        else:
            assert counts.item() == 1
            assert emitted[0, 0] == v_logits[0].argmax()
            assert torch.all(emitted[:, 1:] == -1)
        outs[on] = (tokens, seen, accepted, sampler.rejections[-1])
    _assert_same(outs[False], outs[True])
    assert outs[True][0].dtype == torch.int32


@pytest.mark.cpu_only
def test_dspark_v41_draft_rng_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """The V4.1 worker's draft block reads its Philox state from the per-token rows: the stock expansion's values,
    full 64-bit offsets included; other slots and batches keep the stock path."""
    from tensorrt_llm._torch.speculative.dspark_v41 import DSv41DSparkWorker

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    meta = _meta(5, on=True)
    meta.is_cuda_graph = True
    meta.advanced_sampling_mode = AdvancedSamplingMode.FULL
    worker = object.__new__(DSv41DSparkWorker)
    worker.enable_single_request_rows()
    slot = meta.rng_draft_slot(0)
    for offset in (96, (1 << 48) + 32):
        _fill_like_populate(meta, PARAMS, offset)
        expected = _worker()._rng_state_per_request(meta, 0, 1, 5, slot=slot)
        actual = worker._rng_state_per_request(meta, 0, 1, 5, slot=slot)
        assert actual[0].data_ptr() == meta.seeds.data_ptr()
        _assert_same(expected, actual)

    # Only the draft slot of one request reads the token rows; the junk rows would show any other read.
    meta.seeds.fill_(0)
    meta.offsets.fill_(-1)
    for end, index in ((1, meta.rng_accept_slot), (2, slot)):
        expected = _worker()._rng_state_per_request(meta, 0, end, 5, slot=index)
        actual = worker._rng_state_per_request(meta, 0, end, 5, slot=index)
        _assert_same(expected, actual)
