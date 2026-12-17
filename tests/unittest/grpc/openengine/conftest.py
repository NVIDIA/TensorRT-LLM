# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from servicer_context import AbortError as AbortError
from servicer_context import FakeServicerContext as FakeServicerContext
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from tensorrt_llm.tokenizer import TransformersTokenizer


@pytest.fixture
def metadata_tokenizer(tmp_path):
    return TransformersTokenizer(
        PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]")),
            unk_token="[UNK]",
            name_or_path=str(tmp_path),
            chat_template="{{ messages }}",
        )
    )
