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

from tensorrt_llm._torch.attention.backends import TrtllmAttentionMetadata
from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpForCausalLM
from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class
from tensorrt_llm.mapping import Mapping


def _text_config_dict() -> dict:
    return {
        "model_type": "qwen4_exp_text",
        "architectures": ["Qwen4ExpForCausalLM"],
        "hidden_size": 128,
        "num_hidden_layers": 1,
        "layer_types": ["full_attention"],
        "full_attention_interval": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "vocab_size": 64,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": None,
        "max_position_embeddings": 32,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "mamba_ssm_dtype": "float32",
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "hidden_act": "silu",
        "hc_count": 4,
        "hc_lowrank": 32,
        "ple_layer_ids": [],
        "ple_embed_dim": 128,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 2048,
        "make_ngram_vocab_size_divisible_by": 128,
        "split_ngram_parts": 128,
        "output_gate_type": "sigmoid",
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 32,
        "indexer_budget": 64,
        "indexer_compress_ratio": 4,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [3, 3, 2],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000,
            "rope_type": "default",
        },
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Model forward requires CUDA")
@torch.inference_mode()
def test_text_model_context_forward() -> None:
    config = Qwen4ExpTextConfig.from_dict(_text_config_dict())
    model_config = ModelConfig(
        pretrained_config=config,
        mapping=Mapping(world_size=1, rank=0, tp_size=1),
        attn_backend="TRTLLM",
        moe_backend="CUTLASS",
        max_num_tokens=3,
        moe_disable_finalize_fusion=True,
    )
    model_class = get_registered_model_class("Qwen4ExpForCausalLM")
    assert model_class is Qwen4ExpForCausalLM
    with torch.device("cuda"):
        model = model_class(model_config).eval()
    generator = torch.Generator(device="cuda").manual_seed(163)
    for parameter in model.parameters():
        parameter.uniform_(-0.1, 0.1, generator=generator)

    input_ids = torch.tensor([3, 5, 7], device="cuda", dtype=torch.long)
    other_ids = torch.tensor([11, 13, 7], device="cuda", dtype=torch.long)
    position_ids = torch.arange(3, device="cuda", dtype=torch.long)

    def metadata():
        result = TrtllmAttentionMetadata(
            max_num_requests=1,
            max_num_tokens=3,
            mapping=model_config.mapping,
            seq_lens=torch.tensor([3], dtype=torch.int32),
            num_contexts=1,
            request_ids=[0],
        )
        result.max_seq_len = 3
        result.prepare()
        return result

    logits = model(
        attn_metadata=metadata(),
        input_ids=input_ids,
        position_ids=position_ids,
        return_context_logits=True,
    )
    embeddings = model.model.embed_tokens(input_ids)
    embedded_logits = model(
        attn_metadata=metadata(),
        inputs_embeds=embeddings,
        orig_input_ids=other_ids,
        position_ids=position_ids,
        return_context_logits=True,
    )
    other_logits = model(
        attn_metadata=metadata(),
        input_ids=other_ids,
        position_ids=position_ids,
        return_context_logits=True,
    )
    for output in (logits, embedded_logits, other_logits):
        assert output.shape == (3, config.vocab_size)
        assert output.dtype == torch.float32
        assert output.is_cuda
        assert torch.isfinite(output).all()
    torch.testing.assert_close(logits, embedded_logits, atol=1e-3, rtol=1e-2)
    assert not torch.allclose(logits[-1], other_logits[-1], atol=1e-4, rtol=1e-3)

    # Keep the final mixer and head, but compute this baseline without the decoder.
    embedding_bundle = torch.cat([embeddings] * config.hc_count, dim=-1)
    bypassed_logits = model.logits_processor(
        embedding_bundle, model.lm_head, metadata(), return_context_logits=True
    )
    assert torch.isfinite(bypassed_logits).all()
    assert not torch.allclose(logits, bypassed_logits, atol=1e-4, rtol=1e-3)
