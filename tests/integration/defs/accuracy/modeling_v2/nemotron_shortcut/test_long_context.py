# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise long-context sparse selection (> index_topk) and attention-DP decoding."""

import pytest

from tensorrt_llm import SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig

from ._common import assert_long_context_passkey
from ._engine import shared_precision_params, shortcut_text_engine


@pytest.mark.parametrize("precision_tp", shared_precision_params("bf16", "nvfp4"))
def test_long_context_passkey(model_root, precision_tp):
    precision, tp = precision_tp
    # Prompt length exceeds index_topk=2048 so sparse selection must pick the early needle.
    with shortcut_text_engine(
        model_root / precision,
        tp=tp,
        max_batch_size=1,
        max_seq_len=6144,
        max_num_tokens=6144,
        kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True, enable_block_reuse=False),
    ) as llm:
        assert_long_context_passkey(llm, min_tokens=4096)


@pytest.mark.parametrize("precision_tp", shared_precision_params("nvfp4"))
def test_attention_dp_matches_tp_generation(model_root, precision_tp):
    precision, tp = precision_tp
    prompts = (
        "Answer with the city name. The capital of France is",
        "Continue the sequence: 10, 20, 30, 40,",
    )
    sampling = SamplingParams(temperature=0, top_k=1, max_tokens=16)

    def run(attn_dp: bool):
        with shortcut_text_engine(
            model_root / precision,
            tp=tp,
            enable_attention_dp=attn_dp,
            max_batch_size=4,
            max_seq_len=512,
            max_num_tokens=512,
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True, enable_block_reuse=False),
        ) as llm:
            return [llm.generate(p, sampling).outputs[0].text for p in prompts]

    tp_out = run(False)
    dp_out = run(True)
    assert "Paris" in tp_out[0] and "Paris" in dp_out[0]
    assert "50" in tp_out[1] and "50" in dp_out[1]
