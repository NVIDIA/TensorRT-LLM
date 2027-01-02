# Copyright (c) 2026 SandAI. All Rights Reserved.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Qwen3.5 text features of MAGI-2."""

import torch
from tokenizers import Regex, pre_tokenizers
from torch import nn
from transformers import AutoTokenizer, PreTrainedTokenizerBase, Qwen3_5TextModel

_MAX_TOKENS = 7000
# The features are the output of the third last layer, before the final norm.
_UNUSED_LAYERS = 2
_CJK = (
    r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC"
    r"\U00020000-\U0002FFFF])"
)


def load_tokenizer(model_dir: str) -> PreTrainedTokenizerBase:
    """Load the tokenizer, changed as in training: every CJK character is split off."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    backend = tokenizer.backend_tokenizer
    split = pre_tokenizers.Split(pattern=Regex(_CJK), behavior="isolated")
    backend.pre_tokenizer = pre_tokenizers.Sequence([split, backend.pre_tokenizer])
    return tokenizer


def load_text_encoder(model_dir: str, device: torch.device) -> Qwen3_5TextModel:
    model = Qwen3_5TextModel.from_pretrained(model_dir, dtype=torch.bfloat16)
    model.layers = model.layers[:-_UNUSED_LAYERS]
    model.norm = nn.Identity()
    return model.to(device).eval().requires_grad_(False)


def tokenize(
    tokenizer: PreTrainedTokenizerBase, text: str, phrase: str
) -> tuple[torch.Tensor, list[int]]:
    """Token ids [1,S] of ``text`` and the tokens that overlap the first mention of ``phrase``."""
    tokens = tokenizer(text, truncation=True, max_length=_MAX_TOKENS, return_offsets_mapping=True)
    start = text.find(phrase)
    mentions = [
        index
        for index, (begin, end) in enumerate(tokens["offset_mapping"])
        if start >= 0 and max(begin, start) < min(end, start + len(phrase))
    ]
    return torch.tensor([tokens["input_ids"]]), mentions
