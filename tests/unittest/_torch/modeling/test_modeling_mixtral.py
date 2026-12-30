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
from transformers import MixtralConfig
from transformers import MixtralForCausalLM as HFMixtralForCausalLM

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.hf.mixtral_weight_mapper import MixtralHfWeightMapper
from tensorrt_llm._torch.models.modeling_mixtral import MixtralDecoderLayer, MixtralForCausalLM
from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_mixtral_for_causal_lm_forward():
    config = MixtralConfig(
        architectures=["MixtralForCausalLM"],
        vocab_size=64,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=32,
        sliding_window=None,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
    )
    model_class = get_registered_model_class("MixtralForCausalLM")
    assert model_class is MixtralForCausalLM

    model_config = ModelConfig(
        pretrained_config=config,
        attn_backend="TRTLLM",
        moe_backend="CUTLASS",
        moe_disable_finalize_fusion=True,
        max_seq_len=32,
        max_num_tokens=8,
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(42)
        reference = HFMixtralForCausalLM(config)
        # pyrefly: ignore [missing-argument]
        reference = reference.to(device="cuda", dtype=torch.bfloat16).eval()
        for name, parameter in reference.named_parameters():
            if "norm" in name and parameter.ndim == 1:
                parameter.uniform_(0.5, 1.5)
        model = model_class(model_config).cuda().eval()
        weight_mapper = MixtralHfWeightMapper()
        weight_mapper.init_model_and_config(model, model_config)
        model.load_weights(reference.state_dict(), weight_mapper)
        for module in model.modules():
            if hasattr(module, "post_load_weights") and not getattr(
                module, "_weights_removed", False
            ):
                module.post_load_weights()

    assert isinstance(model, MixtralForCausalLM)
    assert len(model.model.layers) == 2
    assert all(isinstance(layer, MixtralDecoderLayer) for layer in model.model.layers)

    input_ids = torch.tensor([[1, 7, 11, 13], [1, 17, 19, 23]], device="cuda", dtype=torch.long)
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

    with torch.no_grad():
        actual_logits = model(
            attn_metadata=metadata,
            input_ids=input_ids.flatten(),
            position_ids=position_ids,
            return_context_logits=True,
        )
        reference_logits = reference(
            input_ids=input_ids,
            use_cache=False,
        ).logits.reshape(8, 64)

    assert actual_logits.shape == (8, 64)
    assert actual_logits.dtype == torch.float32
    assert torch.isfinite(actual_logits).all()
    torch.testing.assert_close(actual_logits, reference_logits.float(), atol=1e-2, rtol=2e-3)
