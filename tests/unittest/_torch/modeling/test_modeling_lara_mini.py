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
"""Lara Mini on a tiny checkpoint, against Hugging Face reference logprobs (_lara_mini_golden)."""

import json
from pathlib import Path
from typing import NamedTuple

import pytest
import torch
from _lara_mini_golden import (
    GOLDEN_PATH,
    PROMPTS,
    TINY_CONFIG,
    state_dict_sha256,
    tiny_state_dict,
    write_tiny_checkpoint,
)

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._torch.configs import LaraMiniConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_lara_mini import LaraMiniMoE
from tensorrt_llm.llmapi import KvCacheConfig, RequestOutput

DECODE_TOKENS = 16
GOLDEN = json.loads(GOLDEN_PATH.read_text())
# Twice the reference's own bf16 error: a one-token window error or RoPE on the global
# layers exceeds it.
TOLERANCE = 2 * GOLDEN["bf16_mean_abs_diff"]


class Generations(NamedTuple):
    decoded: list[RequestOutput]  # per prompt: DECODE_TOKENS greedy tokens with logprobs
    prefilled: list[RequestOutput]  # per prompt + decoded tokens, with prompt logprobs


def _token_logprobs(rows: list[dict], tokens: list[int]) -> torch.Tensor:
    return torch.tensor([row[token].logprob for row, token in zip(rows, tokens)])


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    assert state_dict_sha256(tiny_state_dict()) == GOLDEN["weights_sha256"], (
        "The tiny weights changed (e.g. torch's CPU RNG): regenerate lara_mini_golden.json "
        "with _lara_mini_golden.py"
    )
    return write_tiny_checkpoint(tmp_path_factory.mktemp("lara_mini"))


@pytest.fixture(scope="module", params=[None, 32], ids=["whole_prompt", "chunked_prefill"])
def generations(tiny_checkpoint: Path, request: pytest.FixtureRequest) -> Generations:
    """Greedy decoding, then a prefill over the decoded sequences. With 32-token chunks the
    GDN state and the 16-token window carry across chunks."""
    max_num_tokens = request.param
    chunking = {} if max_num_tokens is None else {"enable_chunked_prefill": True}
    with LLM(
        model=str(tiny_checkpoint),
        skip_tokenizer_init=True,
        max_batch_size=2,
        max_seq_len=128,
        max_num_tokens=max_num_tokens or 128,
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.1),
        **chunking,
    ) as llm:
        decoded = llm.generate(
            PROMPTS,
            SamplingParams(max_tokens=DECODE_TOKENS, temperature=0, logprobs=1, end_id=-1),
        )
        sequences = [
            prompt + list(output.outputs[0].token_ids) for prompt, output in zip(PROMPTS, decoded)
        ]
        prefilled = llm.generate(
            sequences, SamplingParams(max_tokens=1, prompt_logprobs=0, end_id=-1)
        )
    return Generations(decoded, prefilled)


def test_prompt_logprobs_match_hf_reference(generations: Generations):
    diffs = []
    for prompt, prefill, reference in zip(
        PROMPTS, generations.prefilled, GOLDEN["prompt_logprobs"]
    ):
        # Row j scores token j + 1.
        rows = prefill.outputs[0].prompt_logprobs[: len(prompt) - 1]
        diffs.append(_token_logprobs(rows, prompt[1:]) - torch.tensor(reference))
    assert torch.cat(diffs).abs().mean() < TOLERANCE


def test_decode_matches_prefill_of_the_same_tokens(generations: Generations):
    """Decode steps (recurrent GDN update, cached window) score their tokens as a prefill of
    the whole sequence does, within the same bf16 noise bound."""
    diffs = []
    for prompt, decode, prefill in zip(PROMPTS, generations.decoded, generations.prefilled):
        completion = decode.outputs[0]
        assert len(completion.token_ids) == DECODE_TOKENS
        sequence = prompt + list(completion.token_ids)
        rows = prefill.outputs[0].prompt_logprobs[len(prompt) - 1 : len(sequence) - 1]
        prefill_logprobs = _token_logprobs(rows, completion.token_ids)
        decode_logprobs = _token_logprobs(completion.logprobs, completion.token_ids)
        diffs.append(decode_logprobs - prefill_logprobs)
    assert torch.cat(diffs).abs().mean() < TOLERANCE


@pytest.mark.cpu_only
def test_unnormalized_routing_is_rejected():
    config = LaraMiniConfig(**{**TINY_CONFIG, "norm_topk_prob": False})
    with pytest.raises(ValueError, match="norm_topk_prob"):
        LaraMiniMoE(ModelConfig(pretrained_config=config), layer_idx=0, aux_stream_dict={})
