# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare whole-model decode replay with eager execution on new requests."""

from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from tensorrt_llm import SamplingParams
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig

from ._engine import shared_precision_params, shortcut_text_engine

# Reuse the probability-ratio bound from the Nano prefill-graph test and
# ray_orchestrator/multi_gpu/test_accuracy_with_allreduce_strategy.py.
_LOGPROB_TOLERANCE = 2.30


def _compare_decode_outputs(
    expected_ids: list[int],
    expected_logits: torch.Tensor,
    actual_ids: list[int],
    actual_logits: torch.Tensor,
) -> dict[str, float]:
    assert actual_ids == expected_ids
    assert actual_logits.shape == expected_logits.shape
    assert actual_logits.shape[0] == len(actual_ids)
    assert actual_logits.dtype == expected_logits.dtype
    assert torch.equal(torch.isfinite(actual_logits), torch.isfinite(expected_logits))
    rows = torch.arange(len(expected_ids))
    tokens = torch.tensor(expected_ids)
    expected_logprobs = expected_logits.float().log_softmax(-1)[rows, tokens]
    actual_logprobs = actual_logits.float().log_softmax(-1)[rows, tokens]
    assert torch.isfinite(expected_logprobs).all() and torch.isfinite(actual_logprobs).all()
    max_logprob_diff = (actual_logprobs - expected_logprobs).abs().max().item()
    # Native attention may select different reduction geometry during capture.
    # Keep exact greedy tokens and bound probability drift at every aligned step;
    # this default-mode family QA does not require bitwise floating-logit equality.
    assert max_logprob_diff < _LOGPROB_TOLERANCE
    finite = torch.isfinite(expected_logits)
    max_logit_diff = (
        (actual_logits[finite].float() - expected_logits[finite].float()).abs().max().item()
    )
    return {"max_logprob_difference": max_logprob_diff, "max_logit_difference": max_logit_diff}


@pytest.mark.parametrize("precision_tp", shared_precision_params("bf16", "mxfp8", "nvfp4"))
def test_decode_graph_replay_matches_eager(
    model_root: Path,
    precision_tp: tuple[str, int],
    record_property: Callable[[str, object], None],
) -> None:
    precision, tp = precision_tp
    window = 2176
    sampling = SamplingParams(
        temperature=0,
        top_k=1,
        max_tokens=12,
        min_tokens=12,
        ignore_eos=True,
        return_generation_logits=True,
    )

    def generate(graph: bool) -> list[tuple[list[int], torch.Tensor]]:
        with shortcut_text_engine(
            model_root / precision,
            tp=tp,
            max_batch_size=1,
            max_seq_len=window,
            max_num_tokens=window,
            gather_generation_logits=True,
            allreduce_strategy="NCCL",
            cuda_graph_config=(
                CudaGraphConfig(batch_sizes=[1], max_batch_size=1, enable_padding=False)
                if graph
                else None
            ),
            kv_cache_config=KvCacheConfig(
                enable_block_reuse=False, avg_seq_len=window, free_gpu_memory_fraction=0.5
            ),
        ) as llm:
            short = llm.tokenizer.encode(
                "Answer with the name of the city. The capital of France is",
                add_special_tokens=False,
            )
            filler = llm.tokenizer.encode(" It was a quiet afternoon.", add_special_tokens=False)
            fill = 2112 - len(short)
            long = (filler * (-(-fill // len(filler))))[:fill] + short
            assert (len(short), len(long)) == (13, 2112)
            results = []
            for tokens in (short, long):
                sequence = llm.generate(tokens, sampling).outputs[0]
                results.append((list(sequence.token_ids), sequence.generation_logits.cpu()))
            return results

    # Graph policy is fixed at load; a separate eager engine provides the control
    # for replay of complete decode steps on new inputs.
    eager, replayed = generate(False), generate(True)
    for index, ((expected_ids, expected_logits), (actual_ids, actual_logits)) in enumerate(
        zip(eager, replayed, strict=True)
    ):
        assert len(actual_ids) == 12
        metrics = _compare_decode_outputs(expected_ids, expected_logits, actual_ids, actual_logits)
        for name, value in metrics.items():
            record_property(f"prompt_{index}_{name}", value)
        record_property(f"prompt_{index}_token_ids", actual_ids)
