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
from typing import Generator

import pytest
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.llm_data import llm_models_root

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import DecoderCudaGraphs
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.llmapi import CudaGraphConfig, Eagle3DecodingConfig, KvCacheConfig
from tensorrt_llm.watermark import GumbelWatermarkDetector, WatermarkConfig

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
