# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from tensorrt_llm.tokenizer import TransformersTokenizer

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def wrapped_tokenizer():
    backend = Tokenizer(WordLevel({"<unk>": 0, "fox": 1}, unk_token="<unk>"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    tokenizer.add_tokens(["whale"])
    return TransformersTokenizer(tokenizer)


def test_wrapped_tokenizer_reports_full_vocab(wrapped_tokenizer):
    assert wrapped_tokenizer.get_vocab() == {"<unk>": 0, "fox": 1, "whale": 2}


def test_wrapped_tokenizer_total_length_includes_added_tokens(wrapped_tokenizer):
    assert len(wrapped_tokenizer) == 3


def test_wrapped_tokenizer_base_size_excludes_added_tokens(wrapped_tokenizer):
    assert wrapped_tokenizer.vocab_size == 2
