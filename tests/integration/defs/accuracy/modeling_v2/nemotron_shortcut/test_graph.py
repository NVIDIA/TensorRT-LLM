# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare whole-model decode replay with eager execution on new requests."""

from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from tensorrt_llm import SamplingParams
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig

from ._engine import BF16_MEMORY_MIB, shortcut_text_engine

# Reuse the probability-ratio bound from the Nano prefill-graph test and
# ray_orchestrator/multi_gpu/test_accuracy_with_allreduce_strategy.py.
_LOGPROB_TOLERANCE = 2.30
# A greedy-token flip on a captured decode step is only excused when each run's
# margin is within 1.0 nat and the combined preference swing across both runs is
# within 1.35 nats (~3.86x total ratio, vs ~7.4x from two independent 1.0 bounds).
_NEAR_TIE_LOGPROB_GAP = 1.0
_NEAR_TIE_COMBINED_SWING = 1.35
# At least half of the 12 generated tokens must match before excusing a flip.
_MIN_MATCHING_TOKENS = 6


def _allows_near_tie_flip(sm_version: int, precision: str) -> bool:
    # On SM107, TRTLLM FMHA (used by BF16 and MXFP8) can select a different
    # reduction geometry during capture than in eager decode. SM100, SM103 and
    # NVFP4 (which uses the family's Triton sparse attention) match token-for-token.
    return sm_version == 107 and precision in ("bf16", "mxfp8")


def _compare_decode_outputs(
    expected_ids: list[int],
    expected_logits: torch.Tensor,
    actual_ids: list[int],
    actual_logits: torch.Tensor,
    *,
    allow_near_tie_flip: bool = False,
    min_matching_tokens: int = 1,
) -> dict[str, float]:
    assert len(expected_ids) > 0
    assert len(actual_ids) == len(expected_ids)
    assert actual_logits.shape == expected_logits.shape
    assert actual_logits.shape[0] == len(actual_ids)
    assert actual_logits.dtype == expected_logits.dtype
    assert torch.equal(torch.isfinite(actual_logits), torch.isfinite(expected_logits))
    if not allow_near_tie_flip:
        assert actual_ids == expected_ids
    else:
        # Step 0 comes from eager prefill in both engines; CUDA graph replay begins at step 1.
        assert actual_ids[0] == expected_ids[0]
    expected_all = expected_logits.float().log_softmax(-1)
    actual_all = actual_logits.float().log_softmax(-1)
    first_diff = next(
        (step for step, (e, a) in enumerate(zip(expected_ids, actual_ids)) if e != a),
        len(expected_ids),
    )
    replay_token_diff = 0.0
    if first_diff < len(expected_ids):
        assert first_diff >= min_matching_tokens
        eager, replay = expected_ids[first_diff], actual_ids[first_diff]
        eager_step, replay_step = expected_all[first_diff], actual_all[first_diff]
        eager_margin = (eager_step[eager] - eager_step[replay]).abs()
        replay_margin = (replay_step[replay] - replay_step[eager]).abs()
        assert eager_margin < _NEAR_TIE_LOGPROB_GAP
        assert replay_margin < _NEAR_TIE_LOGPROB_GAP
        assert eager_margin + replay_margin < _NEAR_TIE_COMBINED_SWING
        assert torch.isfinite(eager_step[replay]) and torch.isfinite(replay_step[replay])
        replay_token_diff = (replay_step[replay] - eager_step[replay]).abs().item()
        assert replay_token_diff < _LOGPROB_TOLERANCE
    steps = min(first_diff + 1, len(expected_ids))
    rows = torch.arange(steps)
    tokens = torch.tensor(expected_ids[:steps])
    expected_logprobs = expected_all[rows, tokens]
    actual_logprobs = actual_all[rows, tokens]
    assert torch.isfinite(expected_logprobs).all() and torch.isfinite(actual_logprobs).all()
    max_logprob_diff = max(
        (actual_logprobs - expected_logprobs).abs().max().item(), replay_token_diff
    )
    assert max_logprob_diff < _LOGPROB_TOLERANCE
    finite = torch.isfinite(expected_logits[:steps])
    max_logit_diff = (
        (actual_logits[:steps][finite].float() - expected_logits[:steps][finite].float())
        .abs()
        .max()
        .item()
    )
    return {
        "max_logprob_difference": max_logprob_diff,
        "max_logit_difference": max_logit_diff,
        "matching_tokens": first_diff,
    }


@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize(
    "precision",
    [
        pytest.param("bf16", marks=pytest.mark.skip_less_device_memory(BF16_MEMORY_MIB)),
        "mxfp8",
        "nvfp4",
    ],
)
def test_decode_graph_replay_matches_eager(
    model_root: Path,
    precision: str,
    record_property: Callable[[str, object], None],
) -> None:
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
    allow_near_tie_flip = _allows_near_tie_flip(get_sm_version(), precision)
    for index, ((expected_ids, expected_logits), (actual_ids, actual_logits)) in enumerate(
        zip(eager, replayed, strict=True)
    ):
        assert len(actual_ids) == 12
        metrics = _compare_decode_outputs(
            expected_ids,
            expected_logits,
            actual_ids,
            actual_logits,
            allow_near_tie_flip=allow_near_tie_flip,
            min_matching_tokens=_MIN_MATCHING_TOKENS,
        )
        for name, value in metrics.items():
            record_property(f"prompt_{index}_{name}", value)
        record_property(f"prompt_{index}_token_ids", actual_ids)
