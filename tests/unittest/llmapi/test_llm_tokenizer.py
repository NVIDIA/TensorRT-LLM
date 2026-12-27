# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import random

import datasets
import pytest
from utils.util import similar

from tensorrt_llm.tokenizer import TransformersTokenizer
from tensorrt_llm.tokenizer import tokenizer as tokenizer_module

from .llm_test_utils import alpaca_chinese_path, cnn_dailymail_path
from .model_paths import get_model_path, qwen3_tokenizer_model_name

pytestmark = pytest.mark.threadleak(enabled=False)


@pytest.fixture(scope="module")
def sample_texts() -> dict[str, list[str]]:
    cnn = datasets.load_dataset(cnn_dailymail_path, name="3.0.0", split="train[:50]")
    alpaca = datasets.load_dataset(alpaca_chinese_path, split="train[:50]", trust_remote_code=True)
    assert len(cnn) == len(alpaca) == 50
    return {"cnn_dailymail": list(cnn["article"]), "alpaca_chinese": list(alpaca["output_zh"])}


@pytest.mark.parametrize("backend", ["HF", "TRTLLM"])
@pytest.mark.parametrize(
    "tokenizer_dir, clean_up_tokenization_spaces, threshold",
    [
        (get_model_path("gpt2"), False, 0.95),  # BPE
        (get_model_path("bert/bert-base-uncased"), True, 0.95),  # WordPiece
        (get_model_path("t5-small"), True, 0.95),  # SentencePiece
        (get_model_path("llama-models-v2/llama-v2-7b-hf"), False, 0.95),
        (get_model_path("codellama/CodeLlama-7b-Instruct-hf"), False, 0.95),
        (get_model_path(qwen3_tokenizer_model_name), False, 0.95),
        (get_model_path("DeepSeek-R1/DeepSeek-R1"), False, 0.95),
    ],
)
def test_tokenizer_decode_incrementally(
    tokenizer_dir: str,
    clean_up_tokenization_spaces: bool,
    threshold: float,
    backend: str,
    sample_texts: dict[str, list[str]],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(tokenizer_module, "TLLM_INCREMENTAL_DETOKENIZATION_BACKEND", backend)
    rng = random.Random(42)

    tokenizer = TransformersTokenizer.from_pretrained(
        tokenizer_dir,
        legacy=False,
        padding_side="left",
        truncation_side="left",
        trust_remote_code=True,
        use_fast=True,
    )

    num_perfect = 0
    for source, texts in sample_texts.items():
        saw_preflush_progress = False
        for text in texts:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            prompt_len = rng.randint(1, len(token_ids) // 2)
            decoded_text, states = tokenizer.decode_incrementally(token_ids[:prompt_len])
            prompt_text = decoded_text
            for token_id in token_ids[prompt_len:-1]:
                decoded_text, states = tokenizer.decode_incrementally(
                    [token_id], decoded_text, states
                )
            if len(decoded_text) > len(prompt_text):
                saw_preflush_progress = True
            decoded_text, _ = tokenizer.decode_incrementally(
                token_ids[-1:], decoded_text, states, flush=True
            )

            if clean_up_tokenization_spaces and tokenizer.clean_up_tokenization_spaces:
                decoded_text = tokenizer.clean_up_tokenization(decoded_text)
            reference = tokenizer.decode(token_ids)
            if decoded_text == reference:
                num_perfect += 1
            else:
                assert similar(decoded_text, reference, 0.99)
        assert saw_preflush_progress, f"{source}: no continuation text before the final flush"

    assert num_perfect / sum(len(texts) for texts in sample_texts.values()) >= threshold
