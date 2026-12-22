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
"""Ancestral DSpark draft sampling: config, stored proposals, sampling parameters, verification routing, CUDA graphs."""

import types
from typing import Any, Callable, Optional
from unittest.mock import patch

import pytest
import torch
import triton
import triton.language as tl
from _torch.speculative.hw_agnostic.test_block_verification import chi_square

from tensorrt_llm._torch.models.modeling_dspark import _DSparkHeadMixin
from tensorrt_llm._torch.models.modeling_speculative import (
    dspark_markov_chain,
    dspark_markov_step_bias,
)
from tensorrt_llm._torch.speculative import linear_block_verify
from tensorrt_llm._torch.speculative.block_verification import (
    block_acceptance_thresholds,
    block_verify,
    counter_uniforms,
)
from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata, DFlashWorker
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.interface import (
    _RNG_SLOT_SPAN,
    SpeculativeDecodingMode,
    SpecWorkerBase,
)
from tensorrt_llm._torch.speculative.utils import get_spec_metadata
from tensorrt_llm._torch.speculative.vocab_parallel import (
    _gumbel_fine,
    _PairExchange,
    markov_sampled_chain,
)
from tensorrt_llm.llmapi.llm_args import (
    AdvancedSamplingMode,
    DSparkDecodingConfig,
    Eagle3DecodingConfig,
    MTPDecodingConfig,
    TorchLlmArgs,
)

B, K, V, RANK = 4, 3, 32, 8
INT32_MAX = torch.iinfo(torch.int32).max


class _MarkovDrafter(_DSparkHeadMixin):
    """The DSpark head set alone: the worker's sampled path needs nothing else."""

    def __init__(self, markov_w1: torch.Tensor, markov_w2: torch.Tensor) -> None:
        self._dspark_markov_rank = markov_w1.shape[1]
        self.markov_w1 = markov_w1
        self.markov_w2 = markov_w2


def _drafter(
    generator: torch.Generator,
    vocab: int = V,
    scale: float = 1.0,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> _MarkovDrafter:
    w1 = scale * torch.randn(vocab, RANK, generator=generator)
    w2 = torch.randn(vocab, RANK, generator=generator)
    return _MarkovDrafter(w1.to(device, dtype), w2.to(device, dtype))


def _worker(ancestral: bool = True) -> DSparkWorker:
    worker = DSparkWorker.__new__(DSparkWorker)
    torch.nn.Module.__init__(worker)
    worker.spec_config = types.SimpleNamespace(use_ancestral_draft_sampling=ancestral)
    worker.mapping = None
    worker._d2t = None
    worker.force_num_accepted_tokens = 0.0
    return worker


def _metadata(
    num_gens: int,
    *,
    num_contexts: int = 0,
    num_slots: Optional[int] = None,
    vocab: int = V,
    draft_len: int = K,
    temperature: float = 1.0,
    top_k: int = INT32_MAX,
    top_p: float = 1.0,
    min_p: float = 0.0,
    method: str = "standard",
    mode: AdvancedSamplingMode = AdvancedSamplingMode.FULL,
    device: str = "cpu",
) -> types.SimpleNamespace:
    batch = num_contexts + num_gens
    num_slots = num_slots or batch + 1
    return types.SimpleNamespace(
        request_temperatures=torch.full((batch,), temperature, device=device),
        request_top_ks=torch.full((batch,), top_k, dtype=torch.int32, device=device),
        request_top_ps=torch.full((batch,), top_p, device=device),
        request_min_ps=torch.full((batch,), min_p, device=device),
        request_seeds=torch.arange(batch, dtype=torch.int64, device=device) + 11,
        request_offsets=1000 * torch.arange(batch, dtype=torch.int64, device=device),
        use_rejection_sampling=True,
        max_draft_len=draft_len,
        rejection_sample_method=method,
        # Slots in reverse batch order, so a batch-order write would be caught.
        batch_slot_ids=torch.arange(batch, dtype=torch.long, device=device).flip(0),
        draft_probs=torch.full((num_slots, draft_len, vocab), 7.0, device=device),
        draft_probs_last_dim=0,
        dummy_slot_row=0,
        advanced_sampling_mode=mode,
        rng_draft_slot=lambda step: draft_len + 1 + step,
        rng_accept_slot=2 * draft_len + 1,
        is_all_greedy_sample=False,
        wants_advanced_draft_sampling=True,
        is_ragged_verify=False,
        draft_vocab_size=vocab,
        vocab_size=vocab,
    )


def _cpu_sampler(
    generator: torch.Generator, calls: Optional[list] = None
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """Stand-in for the seeded sampler: temperature only, returns what it drew from."""

    def sample(
        mode: Optional[AdvancedSamplingMode],
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        *,
        seed: torch.Tensor,
        offset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if calls is not None:
            calls.append(
                dict(
                    top_ks=top_ks.clone(),
                    top_ps=top_ps.clone(),
                    min_ps=min_ps.clone(),
                    offset=offset.clone(),
                )
            )
        probs = torch.softmax(logits.double() / temperatures.double()[:, None], -1)
        tokens = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        return tokens.to(torch.int32), probs.float()

    return sample


def _sample_with(
    sampler: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    worker: DSparkWorker,
    drafter: _MarkovDrafter,
    base: torch.Tensor,
    anchors: torch.Tensor,
    meta: types.SimpleNamespace,
    num_contexts: int = 0,
) -> tuple[torch.Tensor, int]:
    inputs = {"first_prev_tokens": anchors}
    with patch.object(SpecWorkerBase, "_sample_from_logits_with_probs", staticmethod(sampler)):
        return worker._sample_block_draft_tokens(
            drafter, base, None, inputs, meta, num_contexts, num_contexts + base.shape[0]
        )


def _expected_rows(
    drafter: _MarkovDrafter,
    base: torch.Tensor,
    anchors: torch.Tensor,
    tokens: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """softmax((base_k + bias(drawn k-1)) / T) for every position."""
    prev = torch.cat([anchors.view(-1, 1), tokens[:, :-1].long()], dim=1)
    bias = dspark_markov_step_bias(prev.reshape(-1), drafter.markov_w1, drafter.markov_w2)
    logits = base + bias.view(*prev.shape, -1).to(base.dtype)
    return torch.softmax(logits.double() / temperature, -1).float()


# Configuration


@pytest.mark.parametrize(
    "options",
    [dict(rejection_sample_method="block")],
    ids=["block"],
)
@pytest.mark.cpu_only
def test_llm_args_reject_the_options_without_rejection_sampling(options: dict) -> None:
    with pytest.raises(ValueError, match="use_rejection_sampling=True"):
        TorchLlmArgs(
            model="/tmp/dummy_model",
            skip_tokenizer_init=True,
            speculative_config=MTPDecodingConfig(num_nextn_predict_layers=1, **options),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MTP metadata allocates CUDA buffers")
def test_spec_metadata_carries_the_rejection_options() -> None:
    config = MTPDecodingConfig(
        num_nextn_predict_layers=1,
        use_rejection_sampling=True,
        rejection_sample_method="block",
    )
    model_config = types.SimpleNamespace(
        num_hidden_layers=32, hidden_size=128, vocab_size=1024, torch_dtype=None
    )
    metadata = get_spec_metadata(config, model_config, max_num_requests=4, max_num_tokens=64)
    assert metadata.rejection_sample_method == "block"


_REJECTION_OPTIONS = [dict(rejection_sample_method="block")]


@pytest.mark.cpu_only
def test_ancestral_draft_sampling_is_off_by_default_and_requires_rejection_sampling() -> None:
    config = DSparkDecodingConfig(max_draft_len=7, speculative_model="/path/to/dspark")
    assert config.use_ancestral_draft_sampling is False
    with pytest.raises(ValueError, match="use_rejection_sampling=True"):
        DSparkDecodingConfig(
            max_draft_len=7, speculative_model="/path/to/dspark", use_ancestral_draft_sampling=True
        )
    assert DSparkDecodingConfig(
        max_draft_len=7,
        speculative_model="/path/to/dspark",
        use_rejection_sampling=True,
        use_ancestral_draft_sampling=True,
    ).use_ancestral_draft_sampling
    with pytest.raises(ValueError, match="use_ancestral_draft_sampling=True is not supported"):
        DSparkDecodingConfig(
            max_draft_len=7,
            speculative_model="/path/to/dspark",
            use_rejection_sampling=True,
            use_ancestral_draft_sampling=True,
            enable_confidence_scheduling=True,
            confidence_cost_table_path="/path/to/costs.json",
        )


def _mtp(**kwargs) -> MTPDecodingConfig:
    return MTPDecodingConfig(num_nextn_predict_layers=1, use_rejection_sampling=True, **kwargs)


def _eagle3(**kwargs) -> Eagle3DecodingConfig:
    return Eagle3DecodingConfig(
        max_draft_len=3, speculative_model="/path/to/eagle3", use_rejection_sampling=True, **kwargs
    )


def _dspark(**kwargs) -> DSparkDecodingConfig:
    return DSparkDecodingConfig(
        max_draft_len=7,
        speculative_model="/path/to/dspark",
        use_rejection_sampling=True,
        **kwargs,
    )


_SETTINGS = {
    "mtp-tree": (_mtp, "use_dynamic_tree", dict(use_dynamic_tree=True, dynamic_tree_max_topK=2)),
    "eagle3-tree": (
        _eagle3,
        "use_dynamic_tree",
        dict(use_dynamic_tree=True, dynamic_tree_max_topK=2),
    ),
    "mtp-relaxed": (
        _mtp,
        "use_relaxed_acceptance_for_thinking",
        dict(use_relaxed_acceptance_for_thinking=True),
    ),
    "dspark-confidence": (
        _dspark,
        "enable_confidence_scheduling",
        dict(enable_confidence_scheduling=True, confidence_cost_table_path="/path/to/costs"),
    ),
}


@pytest.mark.parametrize("method", ["standard", "block"])
@pytest.mark.cpu_only
def test_llm_args_reject_watermarking_with_block_verification(method: str) -> None:
    # The watermark redraws the token after the accepted drafts from the
    # token-level rejection residual, which block verification does not use.
    from tensorrt_llm.watermark.config import WatermarkConfig

    def build() -> TorchLlmArgs:
        return TorchLlmArgs(
            model="/tmp/dummy_model",
            skip_tokenizer_init=True,
            watermark_config=WatermarkConfig(key=1),
            speculative_config=_mtp(rejection_sample_method=method),
        )

    if method == "standard":
        build()
    else:
        with pytest.raises(ValueError, match="rejection_sample_method='block'"):
            build()


@pytest.mark.parametrize("option", _REJECTION_OPTIONS, ids=["block"])
@pytest.mark.parametrize("setting", list(_SETTINGS))
@pytest.mark.cpu_only
def test_rejection_options_are_rejected_where_they_would_not_apply(
    setting: str, option: dict
) -> None:
    # The dynamic tree drafts from a softmax top-k of the raw draft logits;
    # relaxed thinking-phase acceptance accepts drafts without the rejection
    # rule, so drafts drawn without the request's filters could be emitted;
    # confidence scheduling admits no request the rejection path verifies.
    make, name, setting_kwargs = _SETTINGS[setting]
    make(**setting_kwargs)
    make(**option)
    with pytest.raises(ValueError, match=f"{name}=True"):
        make(**setting_kwargs, **option)


# The ancestral chain


@pytest.mark.cpu_only
def test_ancestral_chain_with_argmax_draws_is_the_greedy_chain() -> None:
    generator = torch.Generator().manual_seed(2)
    worker = _worker()
    drafter = _drafter(generator)
    base = torch.randn(B, K, V, generator=generator)
    anchors = torch.randint(V, (B,), generator=generator)

    def argmax_sampler(
        mode: Optional[AdvancedSamplingMode], logits: torch.Tensor, *params: Any, **rng: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return logits.argmax(-1).to(torch.int32), torch.softmax(logits, -1)

    def step_bias(prev: torch.Tensor, hidden: Optional[torch.Tensor]) -> torch.Tensor:
        return dspark_markov_step_bias(prev, drafter.markov_w1, drafter.markov_w2)

    tokens, _ = _sample_with(argmax_sampler, worker, drafter, base, anchors, _metadata(B))
    greedy, _ = dspark_markov_chain(base, anchors, step_bias, cast_bias_to_logits=True)
    assert torch.equal(tokens.long(), greedy)


# The worker's sampled path


@pytest.mark.cpu_only
def test_only_sampled_drafts_with_a_markov_head_take_the_ancestral_path() -> None:
    """Argmax drafts and drafters without a head keep the DFlash hook: refine, then the block sampler."""
    generator = torch.Generator().manual_seed(3)
    worker = _worker()
    drafter = _drafter(generator)
    base = torch.randn(B, K, V, generator=generator)
    inputs = {"first_prev_tokens": torch.randint(V, (B,), generator=generator)}
    sampled, greedy = _metadata(B), _metadata(B)
    greedy.wants_advanced_draft_sampling = False
    no_head = types.SimpleNamespace(has_markov_head=False)

    # Argmax drafts of a drafter with a head: the DFlash hook, which applies the greedy chain.
    with patch.object(
        DFlashWorker, "_sample_block_draft_tokens", return_value=("dflash", V)
    ) as hook:
        assert worker._sample_block_draft_tokens(drafter, base, None, inputs, greedy, 0, B) == (
            "dflash",
            V,
        )
        hook.assert_called_once()

    # Option off, sampled drafts of a drafter with a head: the DFlash hook.
    with patch.object(
        DFlashWorker, "_sample_block_draft_tokens", return_value=("dflash", V)
    ) as hook:
        assert _worker(ancestral=False)._sample_block_draft_tokens(
            drafter, base, None, inputs, sampled, 0, B
        ) == ("dflash", V)
        hook.assert_called_once()

    # No head, sampled drafts: the real DFlash hook, unrefined logits straight into the block sampler.
    calls = []
    with (
        patch.object(
            SpecWorkerBase,
            "_sample_from_logits_with_probs",
            staticmethod(_cpu_sampler(generator, calls)),
        ),
        patch.object(DSparkWorker, "_apply_dspark_markov_bias") as bias,
    ):
        tokens, vocab = worker._sample_block_draft_tokens(
            no_head, base, None, inputs, sampled, 0, B
        )
    bias.assert_not_called()
    assert len(calls) == 1 and tokens.shape == (B, K) and vocab == V
    assert sampled.draft_probs_last_dim == V

    # Head and sampled drafts: the ancestral walk, one draw per position, no greedy chain.
    calls = []
    with patch.object(DSparkWorker, "_apply_dspark_markov_bias") as bias:
        tokens, _ = _sample_with(
            _cpu_sampler(generator, calls),
            worker,
            drafter,
            base,
            inputs["first_prev_tokens"],
            sampled,
        )
    bias.assert_not_called()
    assert len(calls) == K and tokens.shape == (B, K)


@pytest.mark.cpu_only
def test_an_ancestral_override_applies_only_to_an_opted_in_worker(monkeypatch) -> None:
    from tensorrt_llm._torch.speculative import dspark

    generator = torch.Generator().manual_seed(9)
    drafter = _drafter(generator)
    base = torch.randn(B, K, V, generator=generator)
    anchors = torch.randint(V, (B,), generator=generator)
    worker = _worker(ancestral=False)
    drawn = (torch.zeros(B, K, dtype=torch.int32), V)
    seen = []
    monkeypatch.setattr(dspark, "_ANCESTRAL_GLUE_OVERRIDE", None)
    monkeypatch.setattr(dspark, "_ANCESTRAL_BLOCK_OVERRIDE", None)
    dspark.set_ancestral_block_override(lambda *args: seen.append(args) or drawn)
    with patch.object(
        DFlashWorker, "_sample_block_draft_tokens", return_value=("dflash", V)
    ) as hook:
        assert _sample_with(
            _cpu_sampler(generator), worker, drafter, base, anchors, _metadata(B)
        ) == ("dflash", V)
        hook.assert_called_once()
    assert seen == []
    assert worker.enable_ancestral_override()
    assert (
        _sample_with(_cpu_sampler(generator), worker, drafter, base, anchors, _metadata(B)) is drawn
    )
    assert len(seen) == 1 and seen[0][0] is worker


@pytest.mark.parametrize("num_contexts", [0, 2])
@pytest.mark.cpu_only
def test_sampled_block_stores_the_distribution_each_draft_was_drawn_from(num_contexts: int) -> None:
    generator = torch.Generator().manual_seed(4)
    worker = _worker()
    drafter = _drafter(generator)
    base = torch.randn(B, K, V, generator=generator)
    anchors = torch.randint(V, (B,), generator=generator)
    meta = _metadata(B, num_contexts=num_contexts, temperature=0.7)

    tokens, vocab = _sample_with(
        _cpu_sampler(generator), worker, drafter, base, anchors, meta, num_contexts
    )

    assert tokens.dtype == torch.int32 and tokens.shape == (B, K)
    assert vocab == meta.draft_probs_last_dim == V
    gen_slots = meta.batch_slot_ids[num_contexts:]
    expected = _expected_rows(drafter, base, anchors, tokens, temperature=0.7)
    torch.testing.assert_close(meta.draft_probs[gen_slots], expected)
    others = torch.ones(meta.draft_probs.shape[0], dtype=torch.bool)
    others[gen_slots] = False
    assert (meta.draft_probs[others] == 7.0).all()  # context and spare slots untouched


@pytest.mark.parametrize("sampler", ["ancestral", "block", "step"])
@pytest.mark.cpu_only
def test_sampled_drafts_use_the_draft_sampling_parameters(sampler: str) -> None:
    """The ancestral hook and the shared block and step samplers draw with the request's
    filters."""
    generator = torch.Generator().manual_seed(5)
    worker = _worker()
    drafter = _drafter(generator)
    base = torch.randn(B, K, V, generator=generator)
    anchors = torch.randint(V, (B,), generator=generator)
    meta = _metadata(B, top_k=20, top_p=0.95, min_p=0.05)
    calls = []

    if sampler == "ancestral":
        _sample_with(_cpu_sampler(generator, calls), worker, drafter, base, anchors, meta)
        rows = B
    else:
        with patch.object(
            SpecWorkerBase,
            "_sample_from_logits_with_probs",
            staticmethod(_cpu_sampler(generator, calls)),
        ):
            if sampler == "block":
                worker.advanced_sample_draft_block(base, meta, 0, B)
                rows = B * K  # one launch over the flattened block
            else:
                worker.advanced_sample_draft(base[:, 0], meta, B, draft_step=0)
                rows = B

    assert len(calls) == (K if sampler == "ancestral" else 1)
    for step, call in enumerate(calls):
        assert (call["top_ks"] == 20).all()
        torch.testing.assert_close(call["top_ps"], torch.full((rows,), 0.95))
        torch.testing.assert_close(call["min_ps"], torch.full((rows,), 0.05))
        if sampler == "ancestral":
            # Each position draws from its own draft slot of the request's window.
            expected_offset = meta.request_offsets + meta.rng_draft_slot(step) * _RNG_SLOT_SPAN
            assert torch.equal(call["offset"], expected_offset)


# CUDA graphs and the real sampler kernels

_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _capture(fn: Callable[[], Any]) -> tuple[torch.cuda.CUDAGraph, Any]:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()  # warm up outside the graph
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    return graph, out


@_needs_cuda
@pytest.mark.parametrize(
    "mode",
    [AdvancedSamplingMode.NO_TOPK_NO_TOPP, AdvancedSamplingMode.FULL],
    ids=["unfiltered", "filtered"],
)
def test_sampled_block_captures_in_a_cuda_graph(mode: AdvancedSamplingMode) -> None:
    generator = torch.Generator().manual_seed(31)
    vocab, num_gens = 4096, 6
    worker = _worker()
    drafter = _drafter(generator, vocab=vocab, device="cuda")
    base = torch.randn(num_gens, K, vocab, generator=generator).cuda()
    anchors = torch.randint(vocab, (num_gens,), generator=generator).cuda()
    meta = _metadata(
        num_gens,
        vocab=vocab,
        num_slots=num_gens + 1,
        temperature=0.8,
        top_p=0.9,
        mode=mode,
        device="cuda",
    )
    # The last request is CUDA-graph padding: it routes to the scratch row and
    # its logits are garbage.
    meta.dummy_slot_row = num_gens
    meta.batch_slot_ids[-1] = num_gens
    base[-1] = float("nan")
    inputs = {"first_prev_tokens": anchors}

    graph, (tokens, _) = _capture(
        lambda: worker._sample_block_draft_tokens(drafter, base, None, inputs, meta, 0, num_gens)
    )
    meta.draft_probs.fill_(7.0)
    graph.replay()

    real = meta.batch_slot_ids[:-1]
    stored = meta.draft_probs[real]
    torch.testing.assert_close(stored.sum(-1), torch.ones(num_gens - 1, K, device="cuda"))
    assert (stored.gather(-1, tokens[:-1].long().unsqueeze(-1)) > 0).all()
    assert ((tokens >= 0) & (tokens < vocab)).all()
    if mode is AdvancedSamplingMode.NO_TOPK_NO_TOPP:
        expected = _expected_rows(drafter, base[:-1], anchors[:-1], tokens[:-1], temperature=0.8)
        torch.testing.assert_close(stored, expected, atol=1e-5, rtol=1e-4)
    else:
        # top-p 0.9 leaves part of the vocab with no mass.
        assert ((stored == 0).sum(-1) > 0).all()

    # Replays redraw from the new offsets, like successive decode steps.
    first = tokens.clone()
    meta.request_offsets += 1 << 20
    graph.replay()
    assert not torch.equal(first, tokens)


@_needs_cuda
@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16], ids=["fp32_w", "bf16_w"])
def test_unfiltered_chain_draws_follow_the_stored_proposals(w_dtype: torch.dtype) -> None:
    """Without filters the fused chain draws ancestrally, also with use_ancestral_draft_sampling
    off: the joint of two positions is p(d0) p(d1 | d0) under the stored rows, and a greedy
    row takes the argmax chain. BF16 Markov weights over FP32 logits are the checkpoint
    layout: the bias is taken in the weights' dtype, as on the other draft paths."""
    generator = torch.Generator().manual_seed(51)
    vocab, num_gens, draft_len, temperature = 8, 40000, 2, 0.9
    worker = _worker(ancestral=False)
    drafter = _drafter(generator, vocab=vocab, device="cuda", dtype=w_dtype)
    one = torch.randn(1, draft_len, vocab, generator=generator).cuda()
    anchor = torch.randint(vocab, (1,), generator=generator).cuda()
    base, anchors = one.expand(num_gens, -1, -1).contiguous(), anchor.expand(num_gens).contiguous()
    meta = _metadata(
        num_gens,
        vocab=vocab,
        draft_len=draft_len,
        temperature=temperature,
        mode=AdvancedSamplingMode.NO_TOPK_NO_TOPP,
        device="cuda",
    )
    meta.request_temperatures[-1] = 0.0  # one greedy request
    calls = []
    tokens, _ = _sample_with(_cpu_sampler(generator, calls), worker, drafter, base, anchors, meta)
    assert not calls  # the fused chain, not the per-position sampler

    stored = meta.draft_probs[meta.batch_slot_ids]
    sampled = tokens[:-1].long()
    expected = _expected_rows(drafter, base[:-1], anchors[:-1], tokens[:-1], temperature)
    torch.testing.assert_close(stored[:-1], expected, atol=1e-6, rtol=1e-5)
    assert (stored[:-1].gather(-1, sampled.unsqueeze(-1)) > 0).all()

    # Row d0 of `rows`: position 0's distribution and position 1's given d0.
    rows = _expected_rows(
        drafter,
        one.expand(vocab, -1, -1),
        anchor.expand(vocab),
        torch.arange(vocab, device="cuda").view(-1, 1).expand(-1, draft_len),
        temperature,
    ).double()
    joint = rows[0, 0].view(-1, 1) * rows[:, 1]
    histogram = torch.bincount(
        (sampled[:, 0] * vocab + sampled[:, 1]).cpu(), minlength=vocab * vocab
    )
    stat, critical = chi_square(histogram.double(), joint.flatten().cpu())
    assert stat < critical, f"chi-square {stat:.1f} >= {critical:.1f}"

    greedy, _ = dspark_markov_chain(
        one,
        anchor,
        lambda prev, hidden: dspark_markov_step_bias(prev, drafter.markov_w1, drafter.markov_w2),
        cast_bias_to_logits=True,
    )
    assert torch.equal(tokens[-1:].long(), greedy)
    assert torch.equal(
        stored[-1], torch.nn.functional.one_hot(tokens[-1].long(), vocab).to(stored.dtype)
    )


@triton.jit
def _gumbel_fine_kernel(a_ptr, b_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    a = tl.load(a_ptr + offs).to(tl.uint32)
    b = tl.load(b_ptr + offs).to(tl.uint32)
    tl.store(out_ptr + offs, _gumbel_fine(a, b))


@_needs_cuda
def test_chain_noise_reaches_far_tail_tokens() -> None:
    """The chain's Gumbel noise spans about [-2.8, 32.6] and stays finite at the extreme
    words, so a token 35 below its row's maximum logit can still win the draw."""
    words = torch.tensor(
        [[0, 0], [0, 0xFFFFFFFF], [0xFFFFFFFF, 0], [0xFFFFFFFF, 0xFFFFFFFF]], dtype=torch.int64
    )
    a, b = (words[:, i].to(torch.int32).cuda() for i in (0, 1))  # bit pattern of the uint32
    out = torch.empty(4, device="cuda")
    _gumbel_fine_kernel[(1,)](a, b, out, N=4)
    w = (words[:, 0] >> 9).double() + ((words[:, 1] >> 9).double() + 0.5) / 2**23
    w = (w / 2**23).clamp(max=float(torch.tensor(0.99999994, dtype=torch.float32)))
    expected = -torch.log(-torch.log1p(-w))
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.double().cpu(), expected, atol=1e-4, rtol=1e-5)
    assert out.max() > 32.5 and out.min() > -2.9


@pytest.mark.cpu_only
@pytest.mark.parametrize("table", ["w1", "w2"])
def test_chain_rejects_markov_tables_narrower_than_the_logits(table: str) -> None:
    """A draft logits width beyond the Markov tables raises before any kernel launch."""
    vocab, rank = 64, 4
    w1, w2 = torch.zeros(vocab, rank), torch.zeros(vocab, rank)
    if table == "w1":
        w1 = torch.zeros(vocab - 8, rank)
    else:
        w2 = torch.zeros(vocab - 8, rank)
    with pytest.raises(ValueError, match="do not match the draft logits width 64"):
        markov_sampled_chain(
            torch.zeros(1, 1, vocab),
            torch.zeros(1, dtype=torch.int64),
            w1,
            w2,
            torch.ones(1),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, 1, dtype=torch.int64),
            torch.empty(1, 1, vocab),
        )


@_needs_cuda
@pytest.mark.parametrize(
    "logit, temperature", [(2.0**30, 1.0), (128.0, 1 / 4096)], ids=["huge_logit", "tiny_temp"]
)
def test_chain_draws_tied_tokens_evenly_at_large_scaled_logits(
    logit: float, temperature: float
) -> None:
    """Two tied top tokens in different splits are each drawn half the time, as stored, even
    when logit / T is so large that noise added to it unscaled would round away."""
    # Few rows per launch so the vocab spans several splits; batches with distinct RNG
    # offsets accumulate the draws.
    vocab, num_reqs, num_batches, rank = 1 << 17, 64, 64, 8
    layout = _PairExchange(None, 1, 0).layout(num_reqs, vocab, torch.device("cuda"))
    assert layout.splits > 1 and (vocab - 1) // layout.chunk > 0
    base = torch.full((1, 1, vocab), logit - 64 * logit / 2**20, device="cuda")
    base[..., 0] = base[..., vocab - 1] = logit
    base = base.expand(num_reqs, -1, -1).contiguous()
    zeros = torch.zeros(vocab, rank, device="cuda")
    probs = torch.empty(num_reqs, 1, vocab, device="cuda")
    draws = []
    for batch in range(num_batches):
        tokens = markov_sampled_chain(
            base,
            torch.zeros(num_reqs, dtype=torch.int64, device="cuda"),
            zeros,
            zeros,
            torch.full((num_reqs,), temperature, device="cuda"),
            torch.arange(num_reqs, dtype=torch.int64, device="cuda") + 5,
            torch.full((1, num_reqs), batch, dtype=torch.int64, device="cuda"),
            probs,
        )
        torch.testing.assert_close(
            probs[:, 0, [0, vocab - 1]].cpu(), torch.full((num_reqs, 2), 0.5)
        )
        draws.append(tokens.flatten())
    tokens = torch.cat(draws)
    assert set(tokens.tolist()) <= {0, vocab - 1}
    share = (tokens == 0).double().mean().item()
    assert abs(share - 0.5) < 4 * 0.5 / tokens.numel() ** 0.5, share


@_needs_cuda
@pytest.mark.parametrize("method", ["standard", "block"])
def test_rejection_acceptance_routes_and_captures(method: str) -> None:
    generator = torch.Generator().manual_seed(41)
    vocab, num_gens = 2048, 5
    worker = _worker()
    meta = _metadata(
        num_gens,
        vocab=vocab,
        num_slots=num_gens + 1,
        method=method,
        mode=AdvancedSamplingMode.FULL,
        device="cuda",
        top_p=0.95,
    )
    rows = num_gens * (K + 1)
    meta.temperatures = torch.ones(rows, device="cuda")
    meta.top_ks = torch.full((rows,), INT32_MAX, dtype=torch.int32, device="cuda")
    meta.top_ps = torch.full((rows,), 0.95, device="cuda")
    meta.min_ps = torch.zeros(rows, device="cuda")
    logits = 3 * torch.randn(rows, vocab, generator=generator).cuda()
    draft_logits = (
        logits.view(num_gens, K + 1, vocab)[:, :K]
        + torch.randn(num_gens, K, vocab, generator=generator).cuda()
    )
    draft_probs = torch.softmax(draft_logits, -1)
    draft_tokens = torch.multinomial(draft_probs.view(-1, vocab), 1).view(num_gens, K).int()

    def accept() -> tuple[torch.Tensor, torch.Tensor]:
        return worker._sample_and_accept_draft_tokens_rejection(
            logits, draft_tokens, draft_probs, 0, num_gens, meta
        )

    eager_tokens, eager_accepted = accept()
    graph, (graph_tokens, graph_accepted) = _capture(accept)
    graph.replay()
    assert torch.equal(graph_accepted, eager_accepted)
    assert torch.equal(graph_tokens, eager_tokens)
    assert ((eager_accepted >= 1) & (eager_accepted <= K + 1)).all()

    # Replays redraw from the new RNG offsets and verify the new drafts.
    draft_tokens.copy_(torch.multinomial(draft_probs.view(-1, vocab), 1).view(num_gens, K).int())
    meta.request_offsets += 1 << 20
    graph.replay()
    eager_tokens, eager_accepted = accept()
    assert torch.equal(graph_accepted, eager_accepted)
    assert torch.equal(graph_tokens, eager_tokens)

    if method == "block":
        # The decisions are block_verify's on the counter uniforms of the
        # acceptance slot; the emitted token comes from the seeded sampler and
        # must carry residual mass.
        target_probs = SpecWorkerBase._compute_probs_from_logits(
            AdvancedSamplingMode.FULL,
            logits,
            meta.temperatures,
            meta.top_ks,
            meta.top_ps,
            meta.min_ps,
        ).view(num_gens, K + 1, vocab)
        seed = meta.request_seeds
        offset = meta.request_offsets + meta.rng_accept_slot * _RNG_SLOT_SPAN
        drawn = {}

        def record(weights: torch.Tensor) -> torch.Tensor:
            drawn["weights"] = weights
            return eager_tokens[torch.arange(num_gens), eager_accepted.long() - 1]

        expected_tokens, expected_accepted = block_verify(
            draft_tokens,
            draft_probs,
            target_probs,
            counter_uniforms(seed, offset, K),
            sample_emitted=record,
        )
        assert torch.equal(eager_accepted, expected_accepted)
        assert torch.equal(eager_tokens, expected_tokens)
        emitted = eager_tokens[torch.arange(num_gens), eager_accepted.long() - 1].long()
        assert (drawn["weights"].gather(1, emitted[:, None]) > 0).all()


@_needs_cuda
@pytest.mark.parametrize(
    "mode", [AdvancedSamplingMode.FULL, AdvancedSamplingMode.NO_TOPK], ids=["fused", "flashinfer"]
)
@pytest.mark.parametrize("case", ["all_rejected", "mid_block", "all_accepted"])
def test_block_verify_emitted_token_follows_the_residual(
    case: str, mode: AdvancedSamplingMode
) -> None:
    """The seeded sampler of either backend draws the emitted token from the normalized residual.

    Each case pins the accepted length regardless of the uniforms, so thousands
    of rows that differ only in their RNG offset sample one known distribution:
    all drafts impossible under the target -> L = 0 and max(p_0 - q_0, 0);
    draft == target up to position m, impossible from m on -> L = m and
    max(p_m - q_m, 0); draft == target -> L = K and the bonus row p_K.
    """
    generator = torch.Generator().manual_seed(51)
    vocab, rows = 64, 20_000
    worker = _worker()
    meta = _metadata(rows, vocab=vocab, mode=mode, device="cuda")
    target = torch.softmax(torch.randn(1, K + 1, vocab, generator=generator), -1)
    if case in ("all_rejected", "mid_block"):
        position = 0 if case == "all_rejected" else K // 2
        target[:, position:, 0] = 0.0
        target = target / target.sum(-1, keepdim=True)
        draft = torch.softmax(torch.randn(1, K, vocab, generator=generator), -1)
        draft[:, :, 0] = 0.5
        draft = draft / draft.sum(-1, keepdim=True)
        draft[:, :position] = target[:, :position]
        tokens = torch.zeros(1, K, dtype=torch.int32)
        tokens[:, :position] = torch.multinomial(target[0, :position], 1, generator=generator).T
        expected = (target[0, position] - draft[0, position]).clamp_min(0)
    else:
        draft = target[:, :K].clone()
        tokens = torch.multinomial(draft[0], 1).view(1, K).int()
        expected = target[0, K]
        position = K
    expected = expected / expected.sum()
    seed = meta.request_seeds
    offset = meta.request_offsets + 7
    out, accepted = worker._block_verify(
        meta,
        tokens.cuda().expand(rows, -1),
        draft.cuda().expand(rows, -1, -1),
        target.cuda().expand(rows, -1, -1),
        seed,
        offset,
    )
    assert (accepted == position + 1).all()
    histogram = torch.bincount(out[:, position].long().cpu(), minlength=vocab).double()
    stat, critical = chi_square(histogram, expected.double())
    assert stat < critical, f"chi-square {stat:.1f} >= {critical:.1f}"


@_needs_cuda
def test_linear_block_verifier_preserves_thresholds_and_draws() -> None:
    # A small residual split across tiles can change the threshold when added to one.
    tokens = torch.zeros((1, 8), dtype=torch.int32, device="cuda")
    draft = torch.zeros((1, 8, 2048), device="cuda")
    target = torch.zeros((1, 9, 2048), device="cuda")
    draft[:, :, 0] = target[:, :, 0] = 1.0
    target[0, 0, 0], target[0, 0, 1] = 1 - 2**-23, 2**-23
    draft[0, 1, 0] = target[0, 1, 0] = 1 - 2**-23
    draft[0, 1, 1:3] = 2**-24
    target[0, 1, 1] = 2**-24 - 2**-47
    target[0, 1, 3] = 2**-24
    target[0, 1, 1024] = target[0, 1, -1] = 2**-48
    target[0, 5, :2] = 0.5
    draft[0, 5, -1] = torch.nan
    seed = torch.tensor([-0x123456789ABCDEF], device="cuda")
    offset = torch.tensor([(1 << 40) + 31], device="cuda")
    uniforms = counter_uniforms(seed, offset, 8)
    log_weights, thresholds = block_acceptance_thresholds(tokens, draft, target)
    count, weights, log_w, h, draws = linear_block_verify._prepare(
        tokens, draft, target, seed, offset
    )
    torch.testing.assert_close(
        (draws, log_w, h), (uniforms, log_weights, thresholds), atol=0, rtol=0
    )

    def check_emission(expected: torch.Tensor) -> torch.Tensor:
        torch.testing.assert_close(weights, expected, atol=0, rtol=0)
        return expected.argmax(-1)

    _, expected_count = block_verify(tokens, draft, target, uniforms, sample_emitted=check_emission)
    assert torch.equal(count, expected_count)


@_needs_cuda
@torch.inference_mode()
def test_single_request_edits_and_block_verification_replay() -> None:
    """A replay can change the request slot, edit tables, draft IDs and acceptance RNG."""
    meta = DFlashSpecMetadata(
        max_num_requests=1,
        num_seq_slots=2,
        max_draft_len=8,
        max_total_draft_tokens=8,
        runtime_draft_len=8,
        num_generations=1,
        spec_dec_mode=SpeculativeDecodingMode.DSPARK,
        vocab_size=2048,
        enable_penalty=True,
        use_rejection_sampling=True,
        rejection_sample_method="block",
        is_all_greedy_sample=False,
        advanced_sampling_mode=AdvancedSamplingMode.FULL,
    )
    meta.prepare_rejection_sampling_buffers()
    meta.prepare_penalty_buffers()
    meta.prepare_logit_edit_buffers()
    meta.temperatures = torch.ones(9, device="cuda")
    meta.top_ks = torch.full((9,), INT32_MAX, dtype=torch.int32, device="cuda")
    meta.top_ps = torch.full((9,), 0.99, device="cuda")
    meta.min_ps = torch.zeros(9, device="cuda")
    meta.request_seeds = torch.tensor([17], device="cuda")
    meta.request_offsets = torch.zeros_like(meta.request_seeds)
    meta.batch_slot_ids.zero_()
    meta.draft_probs.zero_()
    meta.draft_probs[0, :, 17] = meta.draft_probs[1, :, 5] = 1.0
    meta.draft_tokens = torch.full((8,), 17, dtype=torch.int32, device="cuda")
    logits = torch.full((9, 2048), -torch.inf, device="cuda")
    logits[:, 17] = 2.0
    penalties, edits = meta.penalty_state, meta.logit_edit_state
    edits.shift_rows[0] = False
    counts, tail = penalties.counts.clone(), edits.tail.clone()
    attn = types.SimpleNamespace(num_seqs=1, num_contexts=0)
    stock, worker = _worker(), _worker()
    worker.enable_fused_logit_edits()
    worker.enable_fused_block_verify()

    def restore() -> None:
        penalties.counts.copy_(counts)
        edits.tail.copy_(tail)

    def accept(obj: DSparkWorker) -> tuple[torch.Tensor, torch.Tensor]:
        restore()
        return obj.sample_and_accept_draft_tokens(logits, attn, meta)

    # Both paths must handle this block. A silent fallback would only compare stock to itself.
    with (
        patch.object(SpecWorkerBase, "_edit_target_logits", side_effect=AssertionError),
        patch.object(SpecWorkerBase, "_block_verify", side_effect=AssertionError),
    ):
        graph, replayed = _capture(lambda: accept(worker))

    for slot, expected_length in ((0, 9), (1, 2)):
        if slot:
            meta.batch_slot_ids.fill_(slot)
            meta.request_seeds.fill_(-1)
            meta.request_offsets.fill_((1 << 40) + 576)
            meta.temperatures.fill_(0.8)
            meta.draft_tokens.fill_(5)
            logits[0, 17] = -torch.inf
            logits[:, 5] = 1.0
            logits[1:, 31] = 5.0
            counts[slot, 17] = 2
            penalties.active[slot] = True
            penalties.frequency[slot] = 0.125
            penalties.repetition[slot] = 2.0
            edits.bias_ids[slot, 0], edits.bias_values[slot, 0] = 17, 2.0
            # Ban a second 5 only after the first draft. Verification must emit a replacement.
            edits.ban_tokens[slot, 0] = edits.ban_prefixes[slot, 0, -1] = 5
            edits.ban_valid[slot, 0] = True
        before = logits.clone()
        restore()
        args = (logits, meta.draft_tokens.view(1, 8), 0, 1, meta)
        edited = worker._edit_target_logits(*args)
        torch.testing.assert_close(edited, stock._edit_target_logits(*args), atol=0, rtol=0)
        if slot:
            assert edited[1, 17] == -3.25  # Bias, repetition, frequency, then row shift.
            assert torch.isneginf(edited[1, 5])
        expected = accept(stock)
        assert int(expected[1]) == expected_length
        state = penalties.counts.clone(), edits.tail.clone()
        torch.testing.assert_close(accept(worker), expected, atol=0, rtol=0)
        torch.testing.assert_close((penalties.counts, edits.tail), state, atol=0, rtol=0)
        graph.replay()
        torch.testing.assert_close(replayed, expected, atol=0, rtol=0)
        torch.testing.assert_close((penalties.counts, edits.tail), state, atol=0, rtol=0)
        assert torch.equal(logits, before)

    # A shorter verification window must retain the general worker's layout.
    meta.runtime_draft_len = 7
    meta.draft_tokens = meta.draft_tokens[:7]
    logits = logits[:8]
    with patch.object(worker, "_single_request_edit", side_effect=AssertionError):
        torch.testing.assert_close(accept(worker), accept(stock), atol=0, rtol=0)

    # A separately rounded frequency product would cancel the presence term exactly.
    meta.runtime_draft_len = 8
    meta.draft_tokens = torch.full((8,), 17, dtype=torch.int32, device="cuda")
    meta.batch_slot_ids.zero_()
    penalties.active[0] = True
    penalties.counts[0, 9] = 3
    penalties.presence[0] = -0.3
    penalties.frequency[0] = 0.1
    scores = torch.zeros((9, 2048), device="cuda")
    args = (scores, meta.draft_tokens.view(1, 8), 0, 1, meta)
    torch.testing.assert_close(
        worker._edit_target_logits(*args), stock._edit_target_logits(*args), atol=0, rtol=0
    )
