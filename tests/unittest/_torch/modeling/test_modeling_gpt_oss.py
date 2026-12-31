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
from transformers import GptOssConfig

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_gpt_oss import GptOssForCausalLM
from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._utils import get_sm_version


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.skipif(get_sm_version() < 80, reason="BF16 CUTLASS MoE requires SM80+")
@torch.no_grad()
def test_gpt_oss_for_causal_lm_forward():
    config = GptOssConfig(
        architectures=["GptOssForCausalLM"],
        vocab_size=64,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_local_experts=4,
        num_experts_per_tok=2,
        sliding_window=3,
        max_position_embeddings=32,
        rope_scaling={
            "rope_type": "yarn",
            "factor": 2.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 16,
            "rope_theta": 150000.0,
        },
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
    )
    model_class = get_registered_model_class("GptOssForCausalLM")
    assert model_class is GptOssForCausalLM
    model_config = ModelConfig(
        pretrained_config=config,
        attn_backend="TRTLLM",
        moe_backend="CUTLASS",
        moe_disable_finalize_fusion=True,
        max_num_tokens=5,
        max_seq_len=32,
    )
    with torch.random.fork_rng():
        torch.manual_seed(42)
        model = model_class(model_config).cuda().eval()
        model.setup_aliases()
        for parameter in model.parameters():
            parameter.normal_(mean=0.0, std=0.03)
        for module in model.modules():
            if isinstance(module, RMSNorm):
                module.weight.uniform_(0.5, 1.5)

    def metadata_for(length):
        metadata = TrtllmAttentionMetadata(
            max_num_requests=1,
            max_num_tokens=5,
            num_contexts=1,
            seq_lens=torch.tensor([length], dtype=torch.int32),
            request_ids=[0],
        )
        metadata.max_seq_len = 32
        metadata.prepare()
        return metadata

    input_ids = torch.tensor([1, 7, 11, 13, 17], device="cuda", dtype=torch.long)
    position_ids = torch.arange(5, device="cuda")
    actual_logits = model(
        attn_metadata=metadata_for(5),
        input_ids=input_ids,
        position_ids=position_ids,
        return_context_logits=True,
    )
    assert actual_logits.shape == (5, 64)
    assert actual_logits.dtype == torch.float32
    assert torch.isfinite(actual_logits).all()

    prefix_logits = model(
        attn_metadata=metadata_for(3),
        input_ids=input_ids[:3],
        position_ids=position_ids[:3],
        return_context_logits=True,
    )
    torch.testing.assert_close(actual_logits[:3], prefix_logits, atol=1e-2, rtol=2e-3)

    bypass_logits = torch.nn.functional.linear(
        model.model.embedding.weight[input_ids], model.lm_head.weight
    ).float()
    assert torch.isfinite(bypass_logits).all()
    assert not torch.allclose(actual_logits, bypass_logits, atol=1e-2, rtol=2e-3)

    last_logits = model(
        attn_metadata=metadata_for(5), input_ids=input_ids, position_ids=position_ids
    )
    torch.testing.assert_close(last_logits, actual_logits[-1:], atol=1e-2, rtol=2e-3)
