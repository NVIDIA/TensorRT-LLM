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
from transformers import BertConfig
from transformers import BertForSequenceClassification as HFBertForSequenceClassification

from tensorrt_llm._torch.attention.backends.vanilla import VanillaAttentionMetadata
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_bert import BertForSequenceClassification
from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class


@pytest.fixture
def _disable_tf32_for_reference_parity():
    old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    old_matmul_precision = torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
        torch.set_float32_matmul_precision(old_matmul_precision)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The production BERT layers require CUDA")
@torch.inference_mode()
def test_bert_for_sequence_classification_construction_and_forward(
    _disable_tf32_for_reference_parity,
):
    config = BertConfig(
        architectures=["BertForSequenceClassification"],
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=16,
        type_vocab_size=2,
        num_labels=3,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        pad_token_id=0,
        torch_dtype=torch.float32,
    )
    config._attn_implementation = "eager"
    model_cls = get_registered_model_class("BertForSequenceClassification")
    assert model_cls is BertForSequenceClassification

    with torch.random.fork_rng():
        torch.manual_seed(42)
        reference = HFBertForSequenceClassification(config).cuda().float().eval()
        for name, parameter in reference.named_parameters():
            if parameter.ndim == 1 and name.endswith("LayerNorm.weight"):
                parameter.uniform_(0.5, 1.5)
            else:
                parameter.normal_(mean=0.0, std=0.1)

        # The production loader rounds every parameter to FP16.
        reference.half().float()
        model = (
            model_cls(
                ModelConfig(
                    pretrained_config=config,
                    attn_backend="VANILLA",
                    max_num_tokens=7,
                    max_seq_len=16,
                )
            )
            .cuda()
            .eval()
        )
        model.load_weights(reference.state_dict())
        model.float()

    assert isinstance(model, BertForSequenceClassification)
    assert len(model.model.layers) == 2

    input_ids = torch.tensor([1, 7, 11, 13, 2, 17, 19], device="cuda", dtype=torch.long)
    token_type_ids = torch.tensor([0, 0, 1, 1, 1, 0, 1], device="cuda", dtype=torch.long)
    position_ids = torch.tensor([0, 1, 2, 3, 0, 1, 2], device="cuda", dtype=torch.long)
    lengths = [4, 3]
    metadata = VanillaAttentionMetadata(
        max_num_requests=2,
        max_num_tokens=7,
        kv_cache_manager=None,
        kv_cache_params=KVCacheParams(use_cache=False),
    )
    metadata.seq_lens = torch.tensor(lengths, dtype=torch.int32)
    metadata.num_contexts = 2
    metadata.request_ids = [0, 1]
    metadata.prompt_lens = lengths
    metadata.prepare()

    logits = model(
        attn_metadata=metadata,
        input_ids=input_ids,
        token_type_ids=token_type_ids,
        position_ids=position_ids.unsqueeze(0),
    )
    expected_rows = []
    start = 0
    for length in lengths:
        end = start + length
        expected_rows.append(
            reference(
                input_ids=input_ids[start:end].unsqueeze(0),
                token_type_ids=token_type_ids[start:end].unsqueeze(0),
                position_ids=position_ids[start:end].unsqueeze(0),
            ).logits
        )
        start = end
    expected = torch.cat(expected_rows, dim=0)

    assert logits.shape == (2, config.num_labels)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(logits, expected, rtol=2e-4, atol=2e-5)
