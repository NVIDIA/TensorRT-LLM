# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn
from transformers import T5Config

from tensorrt_llm._torch.models import modeling_t5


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
