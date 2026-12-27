# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Text watermarking together with one-model speculative decoding (Eagle3).

Exact-match verification commits only the target's own samples, so with the keyed sampler a
speculative run must reproduce what plain decoding with the same key generates, and carry
the same watermark. The models default to the Llama-3.1-8B + EAGLE3 pair of the other Eagle3
tests; ``TLLM_WATERMARK_TEST_TARGET`` and ``TLLM_WATERMARK_TEST_DRAFT`` override them.
"""

import gc
import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Generator

import pytest
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.llm_data import llm_models_root

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import DecoderCudaGraphs
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.llmapi import CudaGraphConfig, Eagle3DecodingConfig, KvCacheConfig
from tensorrt_llm.watermark import GumbelWatermarkDetector, WatermarkConfig
from tensorrt_llm.watermark.sampling import (
    gumbel_sample_draft_step,
    gumbel_sample_from_probs,
    keyed_recovery,
)

PROMPTS = [
    "Write a short story about a robot who learns to paint.",
    "Explain how a GPU executes a matrix multiplication.",
    "Describe the water cycle to a ten year old.",
    "Suggest a three day itinerary for Kyoto.",
]
MAX_TOKENS = 96
P_VALUE_THRESHOLD = 1e-4


def _model_paths() -> tuple[str, str]:
    target = os.environ.get("TLLM_WATERMARK_TEST_TARGET")
    draft = os.environ.get("TLLM_WATERMARK_TEST_DRAFT")
    if target and draft:
        return target, draft
    root = llm_models_root()
    if root is None:
        pytest.skip("LLM_MODELS_ROOT is not set")
    target = f"{root}/llama-3.1-model/Llama-3.1-8B-Instruct"
    draft = f"{root}/EAGLE3-LLaMA3.1-Instruct-8B"
    if not (os.path.isdir(target) and os.path.isdir(draft)):
        pytest.skip("target or EAGLE3 draft model not available")
    return target, draft


@contextmanager
def _single_process_context() -> Generator[None, None, None]:
    prev = os.environ.get("TLLM_WORKER_USE_SINGLE_PROCESS")
    os.environ["TLLM_WORKER_USE_SINGLE_PROCESS"] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("TLLM_WORKER_USE_SINGLE_PROCESS", None)
        else:
            os.environ["TLLM_WORKER_USE_SINGLE_PROCESS"] = prev


def _build_llm(
    config: WatermarkConfig,
    *,
    speculative: bool,
    graph_batch_sizes: list[int] | None,
    max_batch_size: int = 8,
    max_seq_len: int = 512,
    use_rejection_sampling: bool = False,
) -> LLM:
    target, draft = _model_paths()
    kwargs: dict[str, object] = dict(
        model=target,
        watermark_config=config,
        kv_cache_config=KvCacheConfig(enable_block_reuse=False, free_gpu_memory_fraction=0.3),
        cuda_graph_config=(
            CudaGraphConfig(batch_sizes=graph_batch_sizes, enable_padding=True)
            if graph_batch_sizes is not None
            else None
        ),
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        max_num_tokens=max_seq_len,
    )
    if speculative:
        kwargs["speculative_config"] = Eagle3DecodingConfig(
            max_draft_len=3,
            speculative_model=draft,
            use_rejection_sampling=use_rejection_sampling,
        )
    return LLM(**kwargs)


def _extract_runs(outputs) -> list[tuple[list[int], list[int]]]:
    return [(o.prompt_token_ids, list(o.outputs[0].token_ids)) for o in outputs]


def _decoder_graphs(llm: LLM) -> DecoderCudaGraphs:
    worker = llm._executor
    assert isinstance(worker, BaseWorker) and worker.engine is not None
    runner = worker.engine.model_engine._runner
    assert isinstance(runner, DecoderRunner)
    return runner._graphs


def _common_prefix(a: list[int], b: list[int]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def _assert_matches_plain(
    plain: list[tuple[list[int], list[int]]],
    speculative: list[tuple[list[int], list[int]]],
    config: WatermarkConfig,
    *,
    check_detection: bool,
) -> None:
    if check_detection:
        detector = GumbelWatermarkDetector(config, p_value_threshold=P_VALUE_THRESHOLD)
        for name, runs in (("plain", plain), ("speculative", speculative)):
            flagged = sum(
                detector.detect(tokens, prompt_token_ids=prompt).is_watermarked
                for prompt, tokens in runs
            )
            assert flagged >= len(runs) - 1, (
                f"{name}: only {flagged}/{len(runs)} outputs carry the mark"
            )
    # A wrong watermark context would break every prompt within a token or two; numerical
    # differences between the two paths flip an occasional near-tie, so at least half must agree.
    # With dual keys a speculative path that ignored the routing would break at the first of the
    # many tokens drawn under the second key, so a longer common prefix is required.
    min_prefix = 16
    agreeing = sum(
        _common_prefix(expected, actual) >= min_prefix
        for (_, expected), (_, actual) in zip(plain, speculative)
    )
    assert agreeing * 2 >= len(plain), f"only {agreeing}/{len(plain)} outputs match plain decoding"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_watermark_spec_guards_reject_bad_draft_buffers() -> None:
    """Reject invalid metadata before any in-place store, including under python -O."""
    rows, vocab = 4, 17
    probs = torch.full((rows, vocab), 1 / vocab, device="cuda")
    seeds = torch.arange(rows, device="cuda")
    active = torch.ones(rows, dtype=torch.bool, device="cuda")
    ids_out = torch.zeros((rows, 3), dtype=torch.int64, device="cuda")[:, 1]
    seeds_out = torch.zeros_like(ids_out)
    store = torch.full((rows + 1, vocab), -1.0, device="cuda")
    args = [probs, seeds, active, seeds.int(), ids_out, seeds_out, seeds, store]
    for i, bad in (
        (0, probs.half()),
        (0, probs[:, ::2]),
        (0, probs[:, :0]),
        (1, seeds.int()),
        (1, seeds[:-1]),
        (2, active.int()),
        (2, active[:, None]),
        (3, seeds.float()),
        (3, seeds[1:]),
        (4, ids_out.float()),
        (4, ids_out[1:]),
        (4, ids_out[:1].expand(rows)),
        (5, seeds.int()),
        (5, seeds[1:]),
        (6, None),
        (6, seeds[:-1]),
        (6, seeds.float()),
        (7, None),
        (7, store.half()),
        (7, store[:, :-1]),
        (7, store[:0]),
        (7, store[:, None, :]),
        (7, store[:1].expand_as(store)),
        *[(idx, tensor.to("meta")) for idx, tensor in enumerate(args)],
    ):
        wrong = args.copy()
        wrong[i] = bad
        with pytest.raises(ValueError):
            gumbel_sample_draft_step(*wrong)
    torch.testing.assert_close(ids_out, torch.zeros_like(ids_out))
    torch.testing.assert_close(seeds_out, torch.zeros_like(seeds_out))
    torch.testing.assert_close(store, torch.full_like(store, -1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_watermark_spec_guards_strided_draft_output() -> None:
    """Permit distinct interleaved rows and reject both unit and non-unit stride collisions."""
    rows, vocab = 5, 17
    slots = torch.tensor([2, 4, 1, 3, 0], device="cuda")
    active = torch.zeros(rows, dtype=torch.bool, device="cuda")
    probs = torch.eye(rows, vocab, device="cuda")
    args = (probs, slots, active, slots.int(), slots.clone(), slots.clone(), slots)
    storage = torch.empty(128, device="cuda")
    for view in (storage[:21].unfold(0, vocab, 1), storage.as_strided((rows, vocab), (4, 6))):
        with pytest.raises(ValueError):
            gumbel_sample_draft_step(*args, view)
    for strides in ((21, 1), (1, 5), (2, 5)):
        view = storage.as_strided((rows, vocab), strides)
        storage.fill_(-1)
        gumbel_sample_draft_step(*args, view)
        torch.testing.assert_close(view[slots], probs, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_watermark_spec_guards_reject_bad_recovery_buffers() -> None:
    """Reject malformed row and window dimensions on gathered and slot-indexed recovery."""
    rows, window, vocab = 4, 6, 17
    accepted = torch.zeros((rows, window), dtype=torch.int32, device="cuda")
    counts = torch.ones(rows, dtype=torch.int32, device="cuda")
    target = torch.full((rows, window, vocab), 1 / vocab, device="cuda")
    draft = target[:, :-1]
    seeds = accepted.long()
    active = accepted.bool()
    slots = torch.arange(rows, device="cuda")
    args = [accepted, counts, target, draft, seeds, active, slots]
    for i, bad in (
        (0, accepted.float()),
        (0, accepted[:, :-1]),
        (0, accepted[1:]),
        (1, counts.float()),
        (1, counts[:-1]),
        (2, target.half()),
        (2, target[:, :0]),
        (2, target[:, :, :0]),
        (3, draft.half()),
        (3, draft[:, :-1]),
        (3, draft[:, :, :-1]),
        (3, draft[:0]),
        (4, accepted),
        (4, seeds[1:]),
        (4, seeds[:, 0]),
        (4, seeds[:, :-1]),
        (5, accepted),
        (5, active[1:]),
        (5, active[:, :-1]),
        (6, slots.int()),
        (6, slots[1:]),
        *[(idx, tensor.to("meta")) for idx, tensor in enumerate(args)],
    ):
        wrong = args.copy()
        wrong[i] = bad
        with pytest.raises(ValueError):
            keyed_recovery(*wrong)
    with pytest.raises(ValueError):
        keyed_recovery(accepted, counts, target, draft[1:], seeds, active)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not hasattr(torch.ops.trtllm, "chain_speculative_sampling_watermarked"),
    reason="needs the slot-indexed CUDA sampler",
)
@pytest.mark.parametrize("vocab,padding", [(127, 3), (16384, 12)])
def test_watermarked_chain_matches_gathered_verification(vocab: int, padding: int) -> None:
    """Replay the same capture with different slots and active positions, including scratch rows."""
    batch, draft_len = 12, 5
    rng = torch.Generator(device="cuda").manual_seed(1234)
    store = torch.rand((batch + 1, draft_len + 2, vocab + padding), generator=rng, device="cuda")
    target = torch.rand((batch, draft_len + 1, vocab), generator=rng, device="cuda")
    store[:, :, :vocab].div_(store[:, :, :vocab].sum(-1, keepdim=True))
    target.div_(target.sum(-1, keepdim=True))
    slots = torch.randperm(batch, device="cuda", generator=rng)
    slots[-2:] = batch
    ids = store[slots, :draft_len, :vocab].argmax(-1).int().contiguous()
    seed = torch.arange(batch, device="cuda")
    offset = seed + 123
    seeds = torch.arange(batch * (draft_len + 1), device="cuda").view(batch, -1)
    active = torch.ones((batch, draft_len + 3), device="cuda", dtype=torch.bool)[:, : draft_len + 1]
    op = torch.ops.trtllm.chain_speculative_sampling_watermarked

    def sample() -> tuple[torch.Tensor, torch.Tensor]:
        raw, counts = op(store, slots, ids, target, seed, offset, active)
        return keyed_recovery(raw, counts, target, store, seeds, active, slots=slots), counts

    sample()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed, counts = sample()
    for i in range(4):
        if i == 1:
            active[: batch * 3 // 4] = False
        elif i == 2:
            active.copy_(seeds % 3 == 0)
        elif i == 3:
            active.fill_(False)
        offset.add_(13)
        slots.copy_(slots.roll(1))
        draft = store[slots, :draft_len, :vocab]
        raw, expected_counts = torch.ops.trtllm.chain_speculative_sampling(
            draft, ids, target, seed, offset
        )
        expected = keyed_recovery(raw, expected_counts, target, draft, seeds, active)
        graph.replay()
        assert torch.equal(counts, expected_counts)
        assert torch.equal(replayed, expected)

    with pytest.raises(RuntimeError, match="slots"):
        op(store, slots.int(), ids, target, seed, offset, active)
    with pytest.raises(RuntimeError, match="active"):
        op(store, slots, ids, target, seed, offset, active[:, :-1])
    with pytest.raises(RuntimeError, match="draft_probs"):
        op(store[:, :1], slots, ids, target, seed, offset, active)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("draft_len,vocab", [(0, 127), (5, 16387)])
def test_watermark_recovery_matches_unfused_draw(draft_len: int, vocab: int) -> None:
    """Exercise strided rows, padding and dynamic rejection positions under graph replay."""
    batch, window = 8, draft_len + 1
    rng = torch.Generator(device="cuda").manual_seed(15)
    shape = (batch, window, 2 * vocab)
    target = torch.rand(shape, generator=rng, device="cuda")[:, :, ::2]
    draft = torch.rand(shape, generator=rng, device="cuda")[:, :draft_len, ::2]
    accepted = torch.arange(batch * window * 2, dtype=torch.int32, device="cuda").view(batch, -1)[
        :, ::2
    ]
    initial = accepted.clone()
    seeds = torch.arange(batch * window * 2, dtype=torch.int64, device="cuda").view(batch, -1)[
        :, ::2
    ]
    active = torch.ones((batch, 2 * window), device="cuda", dtype=torch.bool)[:, ::2]
    active[5] = False
    counts = torch.tensor([1, 1, 1, 2, window, 0, window + 1, -1], device="cuda", dtype=torch.int32)
    if draft_len:
        # Equal rows must draw from the target. A sole positive residual in another
        # split must override all the target candidates from earlier splits.
        draft[:3].copy_(target[:3, :draft_len])
        target[1, 0, -1] = 1
        draft[1, 0, -1] = 0
        # A nonzero subnormal residual can have an infinite score.
        target[2, 0, -1] = 1e-42
        draft[2, 0, -1] = 0
    target[7].zero_()

    def reference() -> torch.Tensor:
        rows = torch.arange(batch, device="cuda")
        pos = (counts.long() - 1).clamp(0, draft_len)
        base = target[rows, pos]
        residual = base.clone()
        if draft_len:
            selected = draft[rows, pos.clamp(max=draft_len - 1)]
            residual = (base - torch.where((pos < draft_len)[:, None], selected, 0)).clamp(min=0)
            residual = torch.where(residual.sum(-1, keepdim=True) > 0, residual, base)
        use_key = active[rows, pos]
        keyed = gumbel_sample_from_probs(residual, seeds[rows, pos], use_key)
        result = initial.clone()
        result[rows, pos] = torch.where(use_key, keyed, initial[rows, pos])
        return result

    args = accepted, counts, target, draft, seeds, active
    assert torch.equal(keyed_recovery(*args), reference())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = keyed_recovery(*args)
    counts.add_(1)
    active.logical_not_()
    graph.replay()
    assert torch.equal(replayed, reference())
    assert torch.equal(accepted, initial)
    assert replayed.data_ptr() != accepted.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("mapped", [False, True])
def test_watermark_draft_step_records_selected_ids_and_seeds(mapped: bool) -> None:
    """Inactive rows store the original draw, and mapping only changes history IDs."""
    batch, vocab, step = 6, 16387, 2
    columns = torch.arange(vocab, device="cuda")
    id_map = None
    if mapped:
        id_map = columns.flip(0)
        id_map[-2] = id_map[7]  # Same probability and same counter produce an exact tie.
    worker = SimpleNamespace(_d2t=None if id_map is None else id_map - columns)
    probs = torch.zeros((batch, vocab), device="cuda")
    probs[:, [7, vocab - 2]] = 0.5
    probs[1].zero_()
    probs[1, 3] = 1
    probs[-2:].fill_(1 / vocab)
    seeds = torch.tensor([11, 23, -13, 41, 89, 50], device="cuda")
    active = torch.tensor([True, False, True, False, False, False], device="cuda")
    draws = torch.tensor([2, 3, 4, 5, 6, 7], device="cuda")
    state = SimpleNamespace(
        handler=SimpleNamespace(plan_draft_step=lambda *args: (seeds, active)),
        drafts=torch.full((batch + 1, 5), -1, device="cuda"),
        draft_seeds=torch.full((batch + 1, 5), -1, device="cuda"),
        enabled=active,
    )
    # A padded capture can have two identical dummy rows routed to the scratch slot.
    slots = torch.tensor([2, 0, 3, 1, batch, batch], device="cuda")
    metadata = SimpleNamespace(batch_slot_ids=slots, watermark=state)
    cache = torch.full((batch + 1, 5, vocab + 5), -1.0, device="cuda")
    expected_cache = cache.clone()
    expected_cache[slots[:-1], step, :vocab] = probs[:-1]
    expected = torch.where(
        active, gumbel_sample_from_probs(probs, seeds, active, id_map), draws.int()
    )
    expected_ids = state.drafts.clone()
    expected_seeds = state.draft_seeds.clone()
    expected_ids[:batch, step] = expected.long() if id_map is None else id_map[expected.long()]
    expected_seeds[:batch, step] = seeds
    actual = SpecWorkerBase._watermark_draft_step(
        worker, metadata, batch, step, draws, probs, draft_probs_out=cache[:, step, :vocab]
    )
    assert torch.equal(cache, expected_cache)
    assert actual.dtype == torch.int32
    assert torch.equal(actual, expected)
    assert torch.equal(state.drafts, expected_ids)
    assert torch.equal(state.draft_seeds, expected_seeds)
    if mapped:
        assert torch.all(actual[active] == 7)


@pytest.mark.high_cuda_memory
@pytest.mark.parametrize("dual_key", [False, True], ids=["single_key", "dual_key"])
def test_eagle3_watermark_matches_plain_decoding(dual_key: bool) -> None:
    if torch.cuda.get_device_properties(0).total_memory / 1e9 < 35:
        pytest.skip("Not enough memory to load target + draft model")
    # Without context deduplication every position is keyed, so the comparison is exact
    # up to numerical differences between the verification and the decoding kernels.
    # With dual keys, exact-match speculation routes tokens between the two keys exactly as plain
    # decoding does for the same seed.
    dual = dict(algorithm="gumbel_dual_key", alpha=0.5) if dual_key else {}
    config = WatermarkConfig(key=0x5EED5EED, deduplicate_contexts="none", **dual)
    sampling_params = SamplingParams(
        max_tokens=MAX_TOKENS, temperature=0.8, top_p=0.95, ignore_eos=True, seed=11
    )
    # For single_key, exercise both eager (via no_cuda_graph) and CUDA-graph replay on one
    # plain and one speculative engine, plus mixed opt-out/greedy and repeated-prompt checks.
    # For dual_key, verify CUDA-graph parity and repeated-prompt routing diversification on
    # the same plain engine.
    batch_sizes = [1, len(PROMPTS)]
    gc.collect()
    with _single_process_context():
        llm_plain = _build_llm(
            config,
            speculative=False,
            graph_batch_sizes=batch_sizes,
            max_batch_size=len(PROMPTS),
        )
    try:
        with llm_plain:
            graphs = _decoder_graphs(llm_plain)
            plain_graph = _extract_runs(llm_plain.generate(PROMPTS, sampling_params))
            plain_eager = None
            if not dual_key:
                with graphs.no_cuda_graph():
                    plain_eager = _extract_runs(llm_plain.generate(PROMPTS, sampling_params))
                    # Repeated prompts with single-key deterministic watermark repeat verbatim.
                    repeat_params = SamplingParams(
                        max_tokens=MAX_TOKENS, temperature=0.8, top_p=0.95, ignore_eos=True
                    )
                    repeated = _extract_runs(
                        [llm_plain.generate([p], repeat_params)[0] for p in PROMPTS * 2]
                    )
                    count = len(PROMPTS)
                    assert all(repeated[i][1] == repeated[i + count][1] for i in range(count))
            else:
                # Dual-key routing (alpha=0.5) diversifies repeated prompts run one at a time.
                with graphs.no_cuda_graph():
                    repeat_params = SamplingParams(
                        max_tokens=MAX_TOKENS, temperature=0.8, top_p=0.95, ignore_eos=True
                    )
                    routed = _extract_runs(
                        [llm_plain.generate([p], repeat_params)[0] for p in PROMPTS * 2]
                    )
                    count = len(PROMPTS)
                    differ = sum(routed[i][1] != routed[i + count][1] for i in range(count))
                    assert differ == count, f"only {differ}/{count} repeated prompts diverged"
    finally:
        graphs = None
        del llm_plain
        gc.collect()
        torch.cuda.empty_cache()

    with _single_process_context():
        llm_spec = _build_llm(
            config,
            speculative=True,
            graph_batch_sizes=batch_sizes,
            max_batch_size=len(PROMPTS),
        )
    try:
        with llm_spec:
            graphs = _decoder_graphs(llm_spec)
            spec_graph = _extract_runs(llm_spec.generate(PROMPTS, sampling_params))
            spec_eager = None
            opt_out_outputs = None
            if not dual_key:
                with graphs.no_cuda_graph():
                    spec_eager = _extract_runs(llm_spec.generate(PROMPTS, sampling_params))
                    base = dict(max_tokens=MAX_TOKENS, temperature=0.8, top_p=0.95, ignore_eos=True)
                    opt_out_outputs = llm_spec.generate(
                        PROMPTS,
                        [
                            SamplingParams(**base),
                            SamplingParams(**base, watermarking=False),
                            SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0, ignore_eos=True),
                            SamplingParams(**base),
                        ],
                    )
    finally:
        graphs = None
        del llm_spec
        gc.collect()
        torch.cuda.empty_cache()

    _assert_matches_plain(plain_graph, spec_graph, config, check_detection=not dual_key)
    if not dual_key:
        assert plain_eager is not None and spec_eager is not None
        _assert_matches_plain(plain_eager, spec_eager, config, check_detection=True)
        assert opt_out_outputs is not None
        detector = GumbelWatermarkDetector(config, p_value_threshold=P_VALUE_THRESHOLD)
        flagged = [
            detector.detect(
                list(o.outputs[0].token_ids), prompt_token_ids=o.prompt_token_ids
            ).is_watermarked
            for o in opt_out_outputs
        ]
        assert not flagged[1], "an opted-out request must not carry the mark"
        assert not flagged[2], "a greedy request cannot carry the mark"
        assert flagged[0] or flagged[3]


@pytest.mark.high_cuda_memory
@pytest.mark.parametrize(
    "watermark_kwargs",
    [dict(algorithm="gumbel_dual_key"), dict(allow_target_only_watermarking=True)],
    ids=["dual_key", "target_only"],
)
def test_eagle3_watermark_with_rejection_sampling(watermark_kwargs: dict[str, object]) -> None:
    if torch.cuda.get_device_properties(0).total_memory / 1e9 < 35:
        pytest.skip("Not enough memory to load target + draft model")
    config = WatermarkConfig(key=0x5EED5EED, deduplicate_contexts="none", **watermark_kwargs)
    gc.collect()
    llm = _build_llm(
        config,
        speculative=True,
        graph_batch_sizes=[len(PROMPTS) * 2],
        max_batch_size=len(PROMPTS) * 2,
        max_seq_len=512,
        use_rejection_sampling=True,
    )
    try:
        with llm:
            outputs = llm.generate(
                PROMPTS * 2,
                SamplingParams(max_tokens=256, temperature=0.8, top_p=0.95, ignore_eos=True),
            )
    finally:
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    detector = GumbelWatermarkDetector(config, p_value_threshold=P_VALUE_THRESHOLD)
    flagged = sum(
        detector.detect(
            list(o.outputs[0].token_ids), prompt_token_ids=o.prompt_token_ids
        ).is_watermarked
        for o in outputs
    )
    # Accepted drafts carry less signal (dual key) or none (target-only) under rejection sampling, so
    # only part of the texts carry a detectable mark (a third to a half in calibration runs); require
    # a quarter.
    assert flagged >= len(outputs) // 4, f"only {flagged}/{len(outputs)} outputs carry the mark"
