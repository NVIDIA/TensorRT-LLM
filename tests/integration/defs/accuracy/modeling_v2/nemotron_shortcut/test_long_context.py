# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise long-context sparse selection (> index_topk) and attention-DP decoding."""

import pytest

from tensorrt_llm import SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig

from ._engine import shared_precision_params, shortcut_text_engine

_PASSKEY = "74926"
_FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n"
)


def _passkey_prompt(tokenizer, min_tokens: int = 4096) -> str:
    prefix = (
        "There is an important info hidden inside a lot of irrelevant text. "
        "Find it and memorize it. I will quiz you about the important information there.\n\n"
    )
    needle = f"The pass key is {_PASSKEY}. Remember it. {_PASSKEY} is the pass key.\n"
    suffix = "\nWhat is the pass key? The pass key is"
    body = prefix + (_FILLER * 8) + needle
    while len(tokenizer.encode(body + suffix, add_special_tokens=False)) < min_tokens:
        body += _FILLER * 16
    return body + suffix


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
        prompt = _passkey_prompt(llm.tokenizer, min_tokens=4096)
        assert len(llm.tokenizer.encode(prompt, add_special_tokens=False)) > 2048
        output = llm.generate(prompt, SamplingParams(temperature=0, top_k=1, max_tokens=16))
        assert _PASSKEY in output.outputs[0].text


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
