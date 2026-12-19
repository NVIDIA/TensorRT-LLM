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
"""cuda_graph_config.sampling_variants on one-engine Eagle3: only the listed graphs, with their fallbacks."""

import gc
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig
from transformers import LlamaForCausalLM as HFLlamaForCausalLM

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import CudaGraphConfig, Eagle3DecodingConfig, KvCacheConfig
from tensorrt_llm.logger import logger

VOCAB_SIZE = 256
PROMPTS = [
    [1, 3, 5, 7, 9],
    [1, 4, 6, 8, 10],
    [1, 2, 11, 13, 15],
]
GREEDY = SamplingParams(max_tokens=10, temperature=0, end_id=-1)
SAMPLED = SamplingParams(max_tokens=16, temperature=0.8, top_p=0.9, seed=7, end_id=-1)
# A greedy token may flip only at a near tie: top two logprobs within 0.3.
NEAR_TIE = 0.3


def _build_tiny_eagle3_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Create a tiny 4-layer Llama target + 1-layer Eagle3 draft checkpoint with peaked logits."""
    target_dir = tmp_path / "target"
    draft_dir = tmp_path / "draft"
    hidden_size = 512
    intermediate_size = 1024
    num_heads = 4
    num_kv_heads = 1
    head_dim = 128
    config = LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=4,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=VOCAB_SIZE,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        torch_dtype="bfloat16",
    )
    # Use a tiny saved HF checkpoint with well-separated logits so greedy argmax has clear
    # margins and does not flip across tiny BF16 rounding differences.
    torch.manual_seed(42)
    hf_model = HFLlamaForCausalLM(config).to(torch.bfloat16)
    with torch.no_grad():
        hf_model.lm_head.weight.mul_(5.0)
    hf_model.save_pretrained(target_dir)
    del hf_model

    config.architectures = ["LlamaForCausalLMEagle3"]
    config.num_hidden_layers = 1
    config.draft_vocab_size = VOCAB_SIZE
    config.save_pretrained(draft_dir)

    gen = torch.Generator().manual_seed(43)
    dtype = torch.bfloat16
    draft_weights = {
        "fc.weight": torch.randn(hidden_size, hidden_size * 3, generator=gen).to(dtype) * 0.02,
        "midlayer.input_layernorm.weight": torch.ones(hidden_size, dtype=dtype),
        "midlayer.hidden_norm.weight": torch.ones(hidden_size, dtype=dtype),
        "midlayer.post_attention_layernorm.weight": torch.ones(hidden_size, dtype=dtype),
        "midlayer.self_attn.q_proj.weight": torch.randn(
            num_heads * head_dim, hidden_size * 2, generator=gen
        ).to(dtype)
        * 0.02,
        "midlayer.self_attn.k_proj.weight": torch.randn(
            num_kv_heads * head_dim, hidden_size * 2, generator=gen
        ).to(dtype)
        * 0.02,
        "midlayer.self_attn.v_proj.weight": torch.randn(
            num_kv_heads * head_dim, hidden_size * 2, generator=gen
        ).to(dtype)
        * 0.02,
        "midlayer.self_attn.o_proj.weight": torch.randn(
            hidden_size, num_heads * head_dim, generator=gen
        ).to(dtype)
        * 0.02,
        "midlayer.mlp.gate_proj.weight": torch.randn(
            intermediate_size, hidden_size, generator=gen
        ).to(dtype)
        * 0.02,
        "midlayer.mlp.up_proj.weight": torch.randn(
            intermediate_size, hidden_size, generator=gen
        ).to(dtype)
        * 0.02,
        "midlayer.mlp.down_proj.weight": torch.randn(
            hidden_size, intermediate_size, generator=gen
        ).to(dtype)
        * 0.02,
        "norm.weight": torch.ones(hidden_size, dtype=dtype),
    }
    save_file(draft_weights, str(draft_dir / "model.safetensors"))
    return target_dir, draft_dir


def _graph_config(variants: list[str]) -> CudaGraphConfig:
    return CudaGraphConfig(batch_sizes=[1, 2, 4], enable_padding=True, sampling_variants=variants)


def _run(
    target_dir: Path, draft_dir: Path, cuda_graph_config: CudaGraphConfig, *calls
) -> SimpleNamespace:
    """Graph keys, each call's outputs and graph replays, eager-variant notices and vocab size."""
    notices: set[str] = set()
    warning_once = logger.warning_once

    def record_warning_once(*msg, key: str):
        if "runs eagerly" in " ".join(map(str, msg)):
            notices.add(key)
        return warning_once(*msg, key=key)

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        patch.setattr(logger, "warning_once", record_warning_once)
        with LLM(
            model=target_dir,
            speculative_config=Eagle3DecodingConfig(
                max_draft_len=3,
                speculative_model=draft_dir,
                eagle3_layers_to_capture={0, 1, 2},
            ),
            max_batch_size=4,
            max_seq_len=128,
            max_num_tokens=128,
            cuda_graph_config=cuda_graph_config,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False, max_tokens=1024),
            skip_tokenizer_init=True,
        ) as llm:
            runner = llm._executor.engine.model_engine.cuda_graph_runner
            keys = set(runner.graphs)
            replays = 0
            replay = runner.replay

            def counting_replay(*args, **kwargs):
                nonlocal replays
                replays += 1
                return replay(*args, **kwargs)

            patch.setattr(runner, "replay", counting_replay)
            results = []
            for prompts, params in calls:
                start = replays
                outputs = [output.outputs[0] for output in llm.generate(prompts, params)]
                results.append((outputs, replays - start))
            runner = None
        del llm
        gc.collect(2)
        torch.cuda.empty_cache()
    return SimpleNamespace(keys=keys, calls=results, notices=notices, vocab_size=VOCAB_SIZE)


def _greedy_reference(target_dir: Path, sampled_first_token: int):
    """Greedy references for the original prompts and the sampled request after its first token."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        with LLM(
            model=target_dir,
            max_batch_size=4,
            max_seq_len=128,
            max_num_tokens=128,
            cuda_graph_config=None,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False, max_tokens=1024),
            skip_tokenizer_init=True,
        ) as llm:
            params = SamplingParams(
                max_tokens=GREEDY.max_tokens, temperature=0, end_id=-1, logprobs=2
            )
            outputs = [output.outputs[0] for output in llm.generate(PROMPTS, params)]
            sampled_reference = llm.generate(
                [PROMPTS[0] + [sampled_first_token]],
                SamplingParams(
                    max_tokens=SAMPLED.max_tokens - 1, temperature=0, end_id=-1, logprobs=2
                ),
            )[0].outputs[0]
        del llm
        gc.collect(2)
        torch.cuda.empty_cache()
        return outputs, sampled_reference


def _assert_greedy(outputs, reference) -> None:
    """Each output follows the reference until it takes the runner-up at a near tie."""
    for output, ref in zip(outputs, reference, strict=True):
        assert len(ref.logprobs) == len(ref.token_ids) > 0
        for token, ref_token, ref_step in zip(output.token_ids, ref.token_ids, ref.logprobs):
            if token != ref_token:
                runner_up = max(
                    (c for c in ref_step if c != ref_token), key=lambda c: ref_step[c].logprob
                )
                assert token == runner_up
                assert ref_step[ref_token].logprob - ref_step[runner_up].logprob < NEAR_TIE
                break
        else:
            assert len(output.token_ids) == len(ref.token_ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_sampling_variants_capture_only_the_listed_graphs(tmp_path: Path):
    target_dir, draft_dir = _build_tiny_eagle3_dirs(tmp_path)
    greedy = _run(
        target_dir, draft_dir, _graph_config(["greedy"]), (PROMPTS, GREEDY), (PROMPTS[:1], SAMPLED)
    )
    advanced = _run(
        target_dir,
        draft_dir,
        _graph_config(["advanced"]),
        (PROMPTS, GREEDY),
        (PROMPTS[:1], SAMPLED),
    )
    (greedy_outputs, greedy_replays), ((sampled,), sampled_replays) = greedy.calls
    (advanced_outputs, advanced_replays), ((advanced_sampled,), advanced_sampled_replays) = (
        advanced.calls
    )

    # Each engine captures one variant of the same graph shapes.
    assert greedy.keys and all(key.is_all_greedy_sample for key in greedy.keys)
    assert not any(key.is_all_greedy_sample for key in advanced.keys)
    assert {key._replace(is_all_greedy_sample=True) for key in advanced.keys} == greedy.keys

    # Without greedy graphs, greedy requests replay the advanced ones and still decode greedily.
    assert advanced_replays > 0 and advanced.notices == set()
    assert advanced_sampled_replays > 0
    assert len(advanced_sampled.token_ids) == SAMPLED.max_tokens
    assert all(0 <= token < advanced.vocab_size for token in advanced_sampled.token_ids)
    reference, sampled_reference = _greedy_reference(target_dir, advanced_sampled.token_ids[0])
    _assert_greedy(greedy_outputs, reference)
    _assert_greedy(advanced_outputs, reference)
    assert (
        len(sampled_reference.token_ids)
        == len(sampled_reference.logprobs)
        == SAMPLED.max_tokens - 1
    )
    with pytest.raises(AssertionError):
        _assert_greedy(
            [SimpleNamespace(token_ids=advanced_sampled.token_ids[1:])], [sampled_reference]
        )

    # Without advanced graphs, the sampled request runs eagerly under the once-per-variant warning.
    assert greedy_replays > 0 and sampled_replays == 0
    assert greedy.notices == {"uncaptured_sampling_variant_advanced"}
    assert len(sampled.token_ids) == SAMPLED.max_tokens
    assert all(0 <= token < greedy.vocab_size for token in sampled.token_ids)
