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

import json
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config
from transformers import Qwen3ForCausalLM as HFQwen3ForCausalLM

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_qwen3 import Qwen3ForTextReranking
from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@torch.inference_mode()
def test_qwen3_for_text_reranking_forward(tmp_path: Path):
    yes_token_id, no_token_id = 3, 4
    score_config_dir = tmp_path / "1_LogitScore"
    score_config_dir.mkdir()
    (score_config_dir / "config.json").write_text(
        json.dumps({"true_token_id": yes_token_id, "false_token_id": no_token_id}),
        encoding="utf-8",
    )
    config = Qwen3Config(
        architectures=["Qwen3ForTextReranking"],
        vocab_size=64,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=32,
        rope_scaling=None,
        attention_bias=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
    )
    config._name_or_path = str(tmp_path)
    model_class = get_registered_model_class("Qwen3ForTextReranking")
    assert model_class is Qwen3ForTextReranking

    with torch.random.fork_rng():
        torch.manual_seed(42)
        reference = HFQwen3ForCausalLM(config)
        # pyrefly: ignore [missing-argument]
        reference = reference.to(device="cuda", dtype=torch.bfloat16).eval()
        for name, parameter in reference.named_parameters():
            if "norm" in name and parameter.ndim == 1:
                parameter.uniform_(0.5, 1.5)
        model = (
            model_class(
                ModelConfig(
                    pretrained_config=config,
                    attn_backend="TRTLLM",
                    max_seq_len=32,
                    max_num_tokens=7,
                )
            )
            .cuda()
            .eval()
        )
        model.load_weights(dict(reference.state_dict()))

    sequences = [
        torch.tensor([1, 7, 11], device="cuda", dtype=torch.long),
        torch.tensor([1, 17, 19, 23], device="cuda", dtype=torch.long),
    ]
    position_ids = torch.cat([torch.arange(len(seq), device="cuda") for seq in sequences])
    metadata = TrtllmAttentionMetadata(
        max_num_requests=2,
        max_num_tokens=7,
        num_contexts=2,
        seq_lens=torch.tensor([3, 4], dtype=torch.int32),
        request_ids=[0, 1],
        position_ids=position_ids,
    )
    metadata.max_seq_len = 32
    metadata.prepare()

    actual_scores = model(
        attn_metadata=metadata,
        input_ids=torch.cat(sequences),
        position_ids=position_ids,
    )
    reference_scores = []
    for sequence in sequences:
        last_logits = (
            reference(input_ids=sequence.unsqueeze(0), use_cache=False).logits[0, -1].float()
        )
        reference_scores.append(last_logits[yes_token_id] - last_logits[no_token_id])
    expected_scores = torch.stack(reference_scores).unsqueeze(-1)

    assert actual_scores.shape == (2, 1)
    assert torch.isfinite(actual_scores).all()
    assert torch.isfinite(expected_scores).all()
    torch.testing.assert_close(actual_scores.float(), expected_scores, atol=1e-2, rtol=2e-3)
