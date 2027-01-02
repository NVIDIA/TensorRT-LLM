# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from tensorrt_llm._torch.visual_gen.modeling_v2.models.magi2.components.prompt import FIGURE_MARK
from tensorrt_llm._torch.visual_gen.modeling_v2.models.magi2.components.text_encoder import tokenize

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "words, num_tokens, mark",
    [(2, 6, [2, 3, 4, 5]), (6999, 7000, [6999]), (7000, 7000, [])],
    ids=["whole", "cut", "beyond-the-limit"],
)
def test_figure_mark_tokens_up_to_the_length_limit(words, num_tokens, mark) -> None:
    backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    # The mark splits into "<", "Figure", "1" and ">".
    ids, mentions = tokenize(tokenizer, "boat " * words + FIGURE_MARK, FIGURE_MARK)
    assert ids.shape == (1, num_tokens) and mentions == mark
