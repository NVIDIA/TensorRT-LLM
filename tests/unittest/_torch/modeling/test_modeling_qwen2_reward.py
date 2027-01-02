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
from transformers import Qwen2Model as HFQwen2Model

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_qwen import Qwen2ForRewardModel, QwenDecoderLayer
from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_qwen2_reward_model_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLLM_FMHA_LIBS", "fallback")
    config = Qwen2Config(
        architectures=["Qwen2ForRewardModel"],
        vocab_size=32,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=16,
        rope_scaling=None,
        attention_bias=True,
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        torch_dtype=torch.float16,
    )
    model_class = get_registered_model_class("Qwen2ForRewardModel")
    assert model_class is Qwen2ForRewardModel
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(42)
        reference = HFQwen2Model(config)
        # pyrefly: ignore [missing-argument]
        reference = reference.to(device="cuda", dtype=torch.float16).eval()
        for name, parameter in reference.named_parameters():
            if name.endswith("norm.weight"):
                parameter.uniform_(0.5, 1.5)
        score_weights = {
            "score.0.weight": torch.randn(
                config.hidden_size, config.hidden_size, device="cuda", dtype=torch.float16
            )
            * 0.1,
            "score.0.bias": torch.randn(config.hidden_size, device="cuda", dtype=torch.float16)
            * 0.05,
            "score.2.weight": torch.randn(1, config.hidden_size, device="cuda", dtype=torch.float16)
            * 0.1,
            "score.2.bias": torch.randn(1, device="cuda", dtype=torch.float16) * 0.05,
        }
        model = (
            model_class(
                ModelConfig(
                    pretrained_config=config,
                    attn_backend="TRTLLM",
                    max_seq_len=16,
                    max_num_tokens=5,
                )
            )
            .cuda()
            .eval()
        )
        weights = {f"model.{name}": tensor for name, tensor in reference.state_dict().items()}
        weights.update(score_weights)
        model.load_weights(weights)

    assert isinstance(model, Qwen2ForRewardModel)
    assert len(model.model.layers) == 1
    assert isinstance(model.model.layers[0], QwenDecoderLayer)
    assert model.num_labels == 1
    assert model.score[2].out_features == 1

    def make_inputs(sequences):
        lengths = [len(sequence) for sequence in sequences]
        input_ids = torch.tensor(
            [token for sequence in sequences for token in sequence],
            device="cuda",
            dtype=torch.long,
        )
        position_ids = torch.cat([torch.arange(length, device="cuda") for length in lengths])
        metadata = TrtllmAttentionMetadata(
            max_num_requests=len(sequences),
            max_num_tokens=sum(lengths),
            num_contexts=len(sequences),
            seq_lens=torch.tensor(lengths, dtype=torch.int32),
            request_ids=list(range(len(sequences))),
            position_ids=position_ids,
        )
        metadata.max_seq_len = 16
        metadata.prepare()
        return {
            "attn_metadata": metadata,
            "input_ids": input_ids,
            "position_ids": position_ids,
        }

    def reference_score(hidden_states: torch.Tensor) -> torch.Tensor:
        projected = torch.nn.functional.linear(
            hidden_states, score_weights["score.0.weight"], score_weights["score.0.bias"]
        )
        return torch.nn.functional.linear(
            torch.relu(projected), score_weights["score.2.weight"], score_weights["score.2.bias"]
        )

    sequences = [[3, 7], [11, 13, 7]]
    actual = model(**make_inputs(sequences))
    individual = torch.cat([model(**make_inputs([sequence])) for sequence in sequences])

    expected_rows = []
    bypassed_rows = []
    for sequence in sequences:
        seq_ids = torch.tensor([sequence], device="cuda", dtype=torch.long)
        ref_hidden = reference(input_ids=seq_ids, use_cache=False).last_hidden_state[0, -1:]
        expected_rows.append(reference_score(ref_hidden))
        ref_emb = reference.embed_tokens(seq_ids)[0, -1:]
        bypassed_rows.append(reference_score(reference.norm(ref_emb)))
    expected = torch.cat(expected_rows, dim=0)
    bypassed = torch.cat(bypassed_rows, dim=0)

    assert actual.shape == (2, 1)
    assert actual.dtype == torch.float16
    assert torch.isfinite(actual).all()
    assert torch.isfinite(expected).all()
    assert torch.isfinite(bypassed).all()
    torch.testing.assert_close(actual, individual, atol=1e-2, rtol=2e-3)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=2e-3)
    assert not torch.allclose(actual, bypassed, atol=1e-2, rtol=2e-3)
