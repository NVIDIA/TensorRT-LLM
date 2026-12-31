# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch
from transformers import Qwen2Config
from transformers import Qwen2ForCausalLM as HFQwen2ForCausalLM

from tensorrt_llm._torch.attention.backends.trtllm import \
    TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.fp8_key_shift import FP8_KEY_SHIFT_ENV
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.model_hooks import \
    walk_full_post_load
from tensorrt_llm._torch.models.modeling_qwen import (Qwen2ForCausalLM,
                                                      QwenDecoderLayer)
from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@torch.inference_mode()
def test_qwen2_for_causal_lm_forward():
    config = Qwen2Config(
        architectures=["Qwen2ForCausalLM"],
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
        rope_scaling=None,
        attention_bias=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        torch_dtype=torch.float16,
    )
    model_class = get_registered_model_class("Qwen2ForCausalLM")
    assert model_class is Qwen2ForCausalLM

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(42)
        reference = HFQwen2ForCausalLM(config)
        # pyrefly: ignore [missing-argument]
        reference = reference.to(device="cuda", dtype=torch.float16).eval()
        model = (model_class(
            ModelConfig(
                pretrained_config=config,
                attn_backend="TRTLLM",
                max_seq_len=32,
                max_num_tokens=8,
            )).cuda().eval())
        model.load_weights(reference.state_dict())

    assert isinstance(model, Qwen2ForCausalLM)
    assert len(model.model.layers) == 2
    assert all(
        isinstance(layer, QwenDecoderLayer) for layer in model.model.layers)

    input_ids = torch.tensor([[1, 7, 11, 13], [1, 17, 19, 23]],
                             device="cuda",
                             dtype=torch.long)
    position_ids = torch.arange(4, device="cuda").repeat(2)
    metadata = TrtllmAttentionMetadata(
        max_num_requests=2,
        max_num_tokens=8,
        num_contexts=2,
        seq_lens=torch.tensor([4, 4], dtype=torch.int32),
        request_ids=[0, 1],
        position_ids=position_ids,
    )
    metadata.max_seq_len = 32
    metadata.prepare()

    actual_logits = model(
        attn_metadata=metadata,
        input_ids=input_ids.flatten(),
        position_ids=position_ids,
        return_context_logits=True,
    )
    reference_logits = reference(input_ids=input_ids,
                                 use_cache=False).logits.reshape(8, 64)

    assert actual_logits.shape == (8, 64)
    assert actual_logits.dtype == torch.float32
    assert torch.isfinite(actual_logits).all()
    torch.testing.assert_close(actual_logits,
                               reference_logits.float(),
                               atol=2e-3,
                               rtol=2e-3)


def _fp8_kv_cache_logits(reference, config, sequences, prompt_lens):
    """Return the logits after each prompt and after each later token.

    One context step runs the prompts, and one generation step runs each later
    token. All steps use an FP8 KV cache.
    """
    model = Qwen2ForCausalLM(
        ModelConfig(
            pretrained_config=config,
            attn_backend="TRTLLM",
            quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        )).cuda().eval()
    model.load_weights(reference.state_dict())
    walk_full_post_load(model)

    batch_size, seq_len = sequences.shape
    request_ids = list(range(batch_size))
    kv_cache_manager = KVCacheManager(
        KvCacheConfig(max_tokens=batch_size * seq_len,
                      enable_block_reuse=False),
        CacheType.SELF,
        num_layers=config.num_hidden_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.hidden_size // config.num_attention_heads,
        tokens_per_block=32,
        max_seq_len=seq_len,
        max_batch_size=batch_size,
        mapping=Mapping(),
        dtype=DataType.FP8,
    )
    logits = []
    try:
        kv_cache_manager.add_dummy_requests(request_ids, [seq_len] * batch_size)
        num_steps = seq_len - max(prompt_lens) + 1
        for step in range(num_steps):
            starts = [0 if step == 0 else n + step - 1 for n in prompt_lens]
            ends = [n + step for n in prompt_lens]
            spans = list(zip(starts, ends, strict=True))
            metadata = TrtllmAttentionMetadata(
                max_num_requests=batch_size,
                max_num_tokens=sum(prompt_lens),
                num_contexts=batch_size if step == 0 else 0,
                seq_lens=torch.tensor([end - start for start, end in spans],
                                      dtype=torch.int32),
                kv_cache_params=KVCacheParams(use_cache=True,
                                              num_cached_tokens_per_seq=starts),
                kv_cache_manager=kv_cache_manager,
                request_ids=request_ids,
                prompt_lens=prompt_lens,
            )
            metadata.max_seq_len = seq_len
            metadata.prepare()
            logits.append(
                model(
                    attn_metadata=metadata,
                    input_ids=torch.cat([
                        tokens[start:end]
                        for tokens, (start,
                                     end) in zip(sequences, spans, strict=True)
                    ]),
                    position_ids=torch.cat([
                        torch.arange(start, end, device="cuda")
                        for start, end in spans
                    ])[None],
                ).clone())
    finally:
        kv_cache_manager.shutdown()
    return torch.stack(logits, dim=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("rope_type", ["default", "yarn"])
@torch.inference_mode()
def test_qwen2_fp8_kv_cache_with_large_k_bias(rope_type, monkeypatch):
    """The logits must agree with HF when the K bias is as large as in Qwen2.5."""
    seq_len = 64
    config = Qwen2Config(
        architectures=["Qwen2ForCausalLM"],
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=seq_len,
        rope_scaling={
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": seq_len,
        } if rope_type == "yarn" else None,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
    )
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(42)
        reference = HFQwen2ForCausalLM(config)
        # pyrefly: ignore [missing-argument]
        reference = reference.to(device="cuda", dtype=torch.float32).eval()
        sequences = torch.randint(3, 64, (2, seq_len), device="cuda")

    # The slowest quarter of the RoPE pairs gets the bias. E4M3 has a step of
    # 16 to 32 in this range, and the keys differ by less than 1.
    num_pairs = config.hidden_size // config.num_attention_heads // 2
    slow_pairs = torch.arange(2 * num_pairs) % num_pairs >= 3 * num_pairs // 4
    for layer in reference.model.layers:
        layer.self_attn.k_proj.bias[slow_pairs] = torch.linspace(
            200, 400, int(slow_pairs.sum()), device="cuda")

    num_steps = 4
    prompt_lens = [seq_len - num_steps + 1, 17]
    reference_logits = reference(input_ids=sequences, use_cache=False).logits
    expected = torch.stack([
        logits[prompt_len - 1:prompt_len - 1 + num_steps] for logits, prompt_len
        in zip(reference_logits, prompt_lens, strict=True)
    ])

    def max_error():
        logits = _fp8_kv_cache_logits(reference, config, sequences, prompt_lens)
        return (logits - expected).abs().max().item()

    error = max_error()
    assert error < 0.03
    # The input must be able to show the loss.
    monkeypatch.setenv(FP8_KEY_SHIFT_ENV, "off")
    assert max_error() > 3 * error
