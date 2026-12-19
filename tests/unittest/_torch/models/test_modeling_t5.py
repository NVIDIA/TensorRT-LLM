# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn
from transformers import T5Config

from tensorrt_llm._torch.models import modeling_t5


@pytest.mark.cpu_only
@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_t5_lm_head_scaling(tie_word_embeddings: bool) -> None:
    config = T5Config(d_model=4, vocab_size=4, tie_word_embeddings=tie_word_embeddings)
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
    torch.testing.assert_close(logits, hidden / 2 if tie_word_embeddings else hidden)
