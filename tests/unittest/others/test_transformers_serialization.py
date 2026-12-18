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
"""Tests for the chat-template serialization guard installed by ``import tensorrt_llm``.

Hugging Face writes each named entry of a dict ``chat_template`` to
``<save_dir>/additional_chat_templates/<name>.jinja`` without checking the name,
so a name such as ``../../x`` writes outside the save directory. The guard must
reject such names and leave ordinary multi-template saves unchanged. These
checks run on CPU.
"""

from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

import tensorrt_llm  # noqa: F401  # installs the guards on import
from tensorrt_llm._transformers_serialization import _install_chat_template_guards

pytestmark = pytest.mark.cpu_only


def _make_tokenizer(chat_template) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = chat_template
    return tokenizer


def _jinja_files(directory: Path) -> list[str]:
    return sorted(str(path.relative_to(directory)) for path in directory.rglob("*.jinja"))


class _TokenizerOnlyProcessor(ProcessorMixin):
    def __init__(self, tokenizer, chat_template=None):
        super().__init__(tokenizer, chat_template=chat_template)


def test_import_installs_guards_once():
    tokenizer_save = PreTrainedTokenizerBase.save_chat_templates
    processor_save = ProcessorMixin.save_pretrained
    assert getattr(tokenizer_save, "_trtllm_chat_template_guard", False)
    assert getattr(processor_save, "_trtllm_chat_template_guard", False)

    _install_chat_template_guards()

    assert PreTrainedTokenizerBase.save_chat_templates is tokenizer_save
    assert ProcessorMixin.save_pretrained is processor_save


def test_tokenizer_save_rejects_escaping_template_name(tmp_path):
    save_dir = tmp_path / "save"
    save_dir.mkdir()
    tokenizer = _make_tokenizer({"default": "{{ 'x' }}", "../../escaped": "{{ 'y' }}"})

    with pytest.raises(ValueError, match="Invalid chat template name"):
        tokenizer.save_pretrained(save_dir)

    assert _jinja_files(tmp_path) == []


def test_tokenizer_save_keeps_named_templates(tmp_path):
    tokenizer = _make_tokenizer({"default": "{{ 'x' }}", "tool_use": "{{ 'y' }}"})

    tokenizer.save_pretrained(tmp_path)

    assert _jinja_files(tmp_path) == [
        "additional_chat_templates/tool_use.jinja",
        "chat_template.jinja",
    ]


def test_processor_save_rejects_escaping_template_name(tmp_path):
    save_dir = tmp_path / "save"
    save_dir.mkdir()
    # The tokenizer template is safe, so only the processor guard can raise.
    processor = _TokenizerOnlyProcessor(
        _make_tokenizer("{{ 'tok' }}"),
        chat_template={"default": "{{ 'x' }}", "../../escaped": "{{ 'y' }}"},
    )

    with pytest.raises(ValueError, match="Invalid chat template name"):
        processor.save_pretrained(save_dir)

    assert _jinja_files(tmp_path) == []


def test_processor_save_keeps_named_templates(tmp_path):
    processor = _TokenizerOnlyProcessor(
        _make_tokenizer("{{ 'tok' }}"),
        chat_template={"default": "{{ 'x' }}", "tool_use": "{{ 'y' }}"},
    )

    processor.save_pretrained(tmp_path)

    assert _jinja_files(tmp_path) == [
        "additional_chat_templates/tool_use.jinja",
        "chat_template.jinja",
    ]
