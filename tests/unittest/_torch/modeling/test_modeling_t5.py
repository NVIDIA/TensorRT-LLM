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

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn
from transformers import T5Config
from transformers import T5ForConditionalGeneration as HFT5ForConditionalGeneration

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models import modeling_t5
from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("config", "expected_scale"),
    [
        pytest.param(T5Config(d_model=4, vocab_size=4, tie_word_embeddings=True), 0.5, id="tied"),
        pytest.param(
            T5Config(d_model=4, vocab_size=4, tie_word_embeddings=False), 1.0, id="untied"
        ),
        pytest.param(
            SimpleNamespace(
                d_model=4, vocab_size=4, torch_dtype=torch.float32, tie_word_embeddings=False
            ),
            1.0,
            id="legacy-untied",
        ),
    ],
)
def test_t5_lm_head_scaling(config: T5Config | SimpleNamespace, expected_scale: float) -> None:
    hidden = torch.tensor([[1.0, 2.0, -3.0, 4.0]])
    decoder = Mock(return_value=hidden)
    decoder.shared_embedding = nn.Embedding.from_pretrained(torch.eye(4))
    head = nn.Linear(4, 4, bias=False)
    head.weight = nn.Parameter(torch.eye(4))

    with (
        patch.object(modeling_t5, "T5Model", return_value=decoder),
        patch.object(modeling_t5, "LMHead", return_value=head),
    ):
        model = modeling_t5.T5ForConditionalGeneration(Mock(pretrained_config=config))

    logits = model(attn_metadata=None, return_context_logits=True)
    torch.testing.assert_close(logits, hidden * expected_scale)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The production T5 layers require CUDA")
@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_t5_for_conditional_generation_construction_and_forward(monkeypatch, tie_word_embeddings):
    def context_metadata(length):
        metadata = TrtllmAttentionMetadata(
            max_num_requests=1,
            max_num_tokens=length,
            kv_cache_manager=None,
        )
        metadata.max_seq_len = length
        metadata.seq_lens = torch.tensor([length], dtype=torch.int32)
        metadata.num_contexts = 1
        metadata.request_ids = [0]
        metadata.prepare()
        return metadata

    monkeypatch.setenv("TLLM_FMHA_LIBS", "fallback")
    torch.manual_seed(0)
    config = T5Config(
        vocab_size=64,
        d_model=128,
        d_kv=64,
        d_ff=256,
        num_heads=2,
        num_layers=1,
        num_decoder_layers=1,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
        tie_word_embeddings=tie_word_embeddings,
        torch_dtype=torch.float16,
    )
    config._attn_implementation = "eager"
    reference = HFT5ForConditionalGeneration(config).cuda().half().eval()
    model_cls = get_registered_model_class("T5ForConditionalGeneration")
    assert model_cls is modeling_t5.T5ForConditionalGeneration
    model = model_cls(ModelConfig(pretrained_config=config, attn_backend="TRTLLM")).cuda().eval()
    assert isinstance(model, modeling_t5.T5ForConditionalGeneration)
    assert len(model.model.encoder.layers) == 1
    assert len(model.model.decoder.layers) == 1
    model.load_weights(
        {name: value.detach().clone() for name, value in reference.state_dict().items()}
    )

    encoder_ids = torch.tensor([3, 7, 11, 5, 9], dtype=torch.int32, device="cuda")
    decoder_ids = torch.tensor([0, 4, 6], dtype=torch.int32, device="cuda")
    encoder_metadata = context_metadata(encoder_ids.numel())
    decoder_metadata = context_metadata(decoder_ids.numel())
    cross_metadata = decoder_metadata.create_cross_metadata([encoder_ids.numel()])
    cross_metadata.max_seq_len = encoder_ids.numel()
    cross_metadata.prepare()
    assert cross_metadata.is_cross

    with torch.inference_mode():
        logits = model(
            attn_metadata=decoder_metadata,
            input_ids=decoder_ids,
            encoder_input_ids=encoder_ids,
            encoder_attn_metadata=encoder_metadata,
            cross_attn_metadata=cross_metadata,
            return_context_logits=True,
        )
        expected = (
            reference(
                input_ids=encoder_ids.long().unsqueeze(0),
                decoder_input_ids=decoder_ids.long().unsqueeze(0),
                use_cache=False,
            )
            .logits.squeeze(0)
            .float()
        )

    assert logits.shape == (decoder_ids.numel(), config.vocab_size)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    # Without the 1/sqrt(d_model) scaling, FP16 projection errors grow by the same factor.
    atol = 1e-2 if tie_word_embeddings else 1e-2 * config.d_model**0.5
    torch.testing.assert_close(logits, expected, rtol=1e-3, atol=atol)
