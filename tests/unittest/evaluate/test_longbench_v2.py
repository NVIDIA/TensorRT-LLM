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

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from tensorrt_llm.evaluate import longbench_v2


def _model_output(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_token_ids=[1],
        outputs=[SimpleNamespace(text=text, token_ids=[2])],
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("apply_chat_template", [True, False])
def test_longbench_cot_answer_pass_respects_chat_template(
    monkeypatch: pytest.MonkeyPatch, apply_chat_template: bool
) -> None:
    sample = {
        "_id": "fixture",
        "context": "The experiment lasted three hours.",
        "question": "How long did the experiment last?",
        "choice_A": "One hour",
        "choice_B": "Two hours",
        "choice_C": "Three hours",
        "choice_D": "Four hours",
        "answer": "C",
        "length": "medium",
        "difficulty": "easy",
        "domain": "Fixture",
        "sub_domain": "Fixture",
    }
    monkeypatch.setattr(longbench_v2, "load_dataset", lambda *args, **kwargs: [sample])
    evaluator = longbench_v2.LongBenchV2(
        cot=True,
        apply_chat_template=apply_chat_template,
        system_prompt="Use the evidence.",
        chat_template_kwargs={"answer_style": "compact"},
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
        chat_template=(
            "{% for message in messages %}<{{ message.role }}>"
            "{{ message.content }}</{{ message.role }}>{% endfor %}"
            "{% if add_generation_prompt %}<assistant>{{ answer_style }}{% endif %}"
        ),
    )
    llm = Mock(tokenizer=tokenizer)
    llm.generate_async.return_value.result.return_value = _model_output(
        "The duration was three hours."
    )
    llm.generate.return_value = [_model_output("The correct answer is (C).")]

    assert evaluator.evaluate(llm) == 100.0
    reasoning_prompt = llm.generate_async.call_args.args[0]
    answer_prompt = llm.generate.call_args.args[0][0]
    assert "The experiment lasted three hours." in reasoning_prompt
    assert "The duration was three hours." in answer_prompt
    for prompt in (reasoning_prompt, answer_prompt):
        if apply_chat_template:
            assert prompt.startswith("<system>Use the evidence.</system><user>")
            assert prompt.endswith("</user><assistant>compact")
        else:
            assert "<system>" not in prompt
            assert "<assistant>" not in prompt
