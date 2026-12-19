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

import pytest

from tensorrt_llm.inputs.utils import apply_chat_template
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.tokenizer.deepseek_v4 import DeepseekV4Tokenizer

pytestmark = pytest.mark.cpu_only


class _DummyTokenizer:
    all_special_tokens = []
    eos_token_id = 1
    pad_token_id = 0
    name_or_path = "dummy"

    def encode(self, text, *args, **kwargs):
        self.last_encoded_text = text
        return [1, 2, 3]


def test_deepseek_v4_chat_template_matches_reference_single_user_prompt():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "Question: 1+1?\nAnswer:",
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )

    assert prompt == (
        "<｜begin▁of▁sentence｜><｜User｜>Question: 1+1?\nAnswer:<｜Assistant｜></think>"
    )


def test_deepseek_v4_chat_template_tokenize_uses_rendered_prompt():
    dummy = _DummyTokenizer()
    tokenizer = DeepseekV4Tokenizer(dummy)

    token_ids = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "hello",
            }
        ],
        tokenize=True,
        add_generation_prompt=True,
    )

    assert token_ids == [1, 2, 3]
    assert dummy.last_encoded_text == (
        "<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>"
    )


def test_deepseek_v4_chat_template_supports_thinking_mode():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "hello",
            }
        ],
        tokenize=False,
        enable_thinking=True,
    )

    assert prompt == ("<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜><think>")


def test_deepseek_v4_chat_template_supports_thinking_alias():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "hello",
            }
        ],
        tokenize=False,
        thinking=True,
    )

    assert prompt == ("<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜><think>")


def test_deepseek_v4_chat_template_supports_thinking_budget():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "hello",
            }
        ],
        tokenize=False,
        thinking_budget=32768,
    )

    assert prompt == ("<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜><think>")


def test_deepseek_v4_chat_template_thinking_budget_zero_disables_thinking():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "hello",
            }
        ],
        tokenize=False,
        thinking_budget=0,
    )

    assert prompt == ("<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>")


def test_deepseek_v4_chat_template_native_thinking_key_wins_over_budget():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "hello",
            }
        ],
        tokenize=False,
        thinking=False,
        thinking_budget=32768,
    )

    assert prompt == ("<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>")


def test_deepseek_v4_chat_template_matches_vllm_add_generation_prompt_behavior():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "hello",
            }
        ],
        tokenize=False,
        add_generation_prompt=False,
    )

    assert prompt == ("<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>")


def test_deepseek_v4_chat_template_accepts_openai_reasoning_effort_values():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    for reasoning_effort in ("none", "low", "medium", "high"):
        prompt = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": "hello",
                }
            ],
            tokenize=False,
            enable_thinking=True,
            reasoning_effort=reasoning_effort,
        )

        assert prompt.endswith("<｜Assistant｜><think>")
        assert "Reasoning Effort: Absolute maximum" not in prompt


def test_deepseek_v4_chat_template_preserves_reference_max_reasoning_effort():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "hello",
            }
        ],
        tokenize=False,
        enable_thinking=True,
        reasoning_effort="max",
    )

    assert prompt.startswith("<｜begin▁of▁sentence｜>Reasoning Effort: Absolute maximum")
    assert prompt.endswith("<｜User｜>hello<｜Assistant｜><think>")


def test_deepseek_v4_chat_template_drops_historical_thinking_without_tools():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "first",
            },
            {
                "role": "assistant",
                "reasoning": "hidden chain",
                "content": "answer",
            },
            {
                "role": "user",
                "content": "second",
            },
        ],
        tokenize=False,
        enable_thinking=True,
    )

    assert "hidden chain" not in prompt
    assert "answer<｜end▁of▁sentence｜>" in prompt
    assert prompt.endswith("<｜User｜>second<｜Assistant｜><think>")


def test_deepseek_v4_chat_template_keeps_historical_thinking_with_tools():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search",
                "parameters": {"type": "object"},
            },
        }
    ]

    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "first",
            },
            {
                "role": "assistant",
                "reasoning": "kept chain",
                "content": "answer",
            },
            {
                "role": "user",
                "content": "second",
            },
        ],
        tools=tools,
        tokenize=False,
        enable_thinking=True,
    )

    assert "kept chain</think>answer<｜end▁of▁sentence｜>" in prompt
    assert prompt.endswith("<｜User｜>second<｜Assistant｜><think>")


def test_deepseek_v4_chat_template_renders_developer_tools_and_latest_reminder():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search",
                "parameters": {"type": "object"},
            },
        }
    ]
    messages = [
        {
            "role": "system",
            "content": "sys",
        },
        {
            "role": "latest_reminder",
            "content": "today",
        },
        {
            "role": "developer",
            "content": "dev",
            "tools": tools,
        },
        {
            "role": "assistant",
            "reasoning": "need search",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": '{"query": "x"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "[0]",
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        enable_thinking=True,
    )

    assert prompt.startswith("<｜begin▁of▁sentence｜>sys<｜latest_reminder｜>today<｜User｜>dev")
    assert "## Tools" in prompt
    assert '<｜DSML｜invoke name="search">' in prompt
    assert "need search</think>" in prompt
    assert "<｜User｜><tool_result>[0]</tool_result><｜Assistant｜><think>" in prompt


def test_deepseek_v4_chat_template_ends_on_handoff_after_trailing_reminder():
    """A trailing reminder must not swallow the generation prompt.

    Clients append transient system messages (task nags, background-task
    notifications) after the last user turn; those are re-roled to
    `latest_reminder`. The reminder itself never emits a turn boundary, so
    without deferring the handoff the prompt ends inside the reminder text with
    `<think>` already open, and the model continues the document rather than
    answering.
    """
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "reminder"},
        ],
        tokenize=False,
        enable_thinking=True,
    )

    assert prompt == (
        "<｜begin▁of▁sentence｜>sys<｜User｜>hi<｜latest_reminder｜>reminder<｜Assistant｜><think>"
    )
    assert prompt.count("<｜Assistant｜>") == 1


def test_deepseek_v4_chat_template_defers_handoff_past_every_trailing_reminder():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "one"},
            {"role": "system", "content": "two"},
        ],
        tokenize=False,
        enable_thinking=True,
    )

    assert prompt.endswith("<｜Assistant｜><think>")
    assert prompt.count("<｜Assistant｜>") == 1
    assert "<｜latest_reminder｜>one<｜latest_reminder｜>two" in prompt


def test_deepseek_v4_chat_template_keeps_handoff_before_mid_conversation_reminder():
    """A reminder with a turn after it keeps the existing layout.

    Here the handoff belongs to the assistant message that follows, and the
    reminder is injected inside that assistant's thinking block.
    """
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "reminder"},
            {"role": "assistant", "content": "answer", "reasoning": "why"},
            {"role": "user", "content": "again"},
        ],
        tokenize=False,
        enable_thinking=True,
    )

    # apply_chat_template drops historical reasoning by default, which also
    # closes the completed turn with </think> rather than opening one.
    assert (
        "<｜User｜>hi<｜Assistant｜></think><｜latest_reminder｜>reminder"
        "answer<｜end▁of▁sentence｜>"
    ) in prompt
    assert prompt.endswith("<｜User｜>again<｜Assistant｜><think>")


def test_deepseek_v4_chat_template_renders_action_task_token():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "system",
                "content": "sys",
            },
            {
                "role": "latest_reminder",
                "content": "today",
            },
            {
                "role": "user",
                "content": "search this",
                "task": "action",
            },
            {
                "role": "assistant",
                "content": "Search",
            },
        ],
        tokenize=False,
    )

    assert prompt == (
        "<｜begin▁of▁sentence｜>sys<｜latest_reminder｜>today"
        "<｜User｜>search this<｜Assistant｜></think><｜action｜>"
        "Search<｜end▁of▁sentence｜>"
    )


def test_deepseek_v4_chat_template_uses_v4_tool_prompt_from_request_tools():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]

    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "Weather?",
            }
        ],
        tools=tools,
        tokenize=False,
    )

    assert "## Tools" in prompt
    assert "<｜DSML｜tool_calls>" in prompt
    assert "</｜DSML｜tool_calls>" in prompt
    assert "function_calls" not in prompt
    assert '"name": "get_weather"' in prompt
    assert prompt.endswith("<｜User｜>Weather?<｜Assistant｜></think>")


def test_deepseek_v4_chat_template_renders_tool_call_history():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())
    messages = [
        {
            "role": "user",
            "content": "List the repo",
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "str_replace_editor",
                        "arguments": '{"command": "view", "path": "/testbed"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "file list",
        },
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False)

    assert '<｜DSML｜invoke name="str_replace_editor">' in prompt
    assert '<｜DSML｜parameter name="command" string="true">view' in prompt
    assert '<｜DSML｜parameter name="path" string="true">/testbed' in prompt
    assert "<｜User｜><tool_result>file list</tool_result><｜Assistant｜></think>" in prompt
    assert 'parameter name="arguments"' not in prompt


def test_deepseek_v4_custom_tokenizer_reuses_loaded_wrapper():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    args = TorchLlmArgs(model="dummy", tokenizer=tokenizer, custom_tokenizer="deepseek_v4")

    assert args.tokenizer is tokenizer


def test_deepseek_v4_server_chat_template_path_uses_custom_tokenizer():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())

    prompt = apply_chat_template(
        model_type="deepseek_v4",
        tokenizer=tokenizer,
        processor=None,
        conversation=[
            {
                "role": "user",
                "content": "hello",
            }
        ],
        add_generation_prompt=True,
        mm_placeholder_counts=[{}],
    )

    assert prompt == ("<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>")


def test_deepseek_v4_server_chat_template_path_forwards_tools():
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search",
                "parameters": {"type": "object"},
            },
        }
    ]

    prompt = apply_chat_template(
        model_type="deepseek_v4",
        tokenizer=tokenizer,
        processor=None,
        conversation=[
            {
                "role": "user",
                "content": "hello",
            }
        ],
        add_generation_prompt=True,
        mm_placeholder_counts=[{}],
        tools=tools,
    )

    assert "<｜DSML｜tool_calls>" in prompt
    assert '"name": "search"' in prompt


def test_deepseek_v4_server_chat_template_path_leaves_pending_media_alone():
    """An image chat request reaches the renderer as the OpenAI server parsed it.

    That is the text (with the model's image placeholder already inserted) plus a "media" list
    of pending loads, which are coroutines and cannot be deep-copied. The renderer must neither
    copy nor consume them; the server awaits them after rendering.
    """

    async def pending_image_load():
        return None

    pending = pending_image_load()
    message = {
        "role": "user",
        "content": "<｜deepseek_image｜>\n\nWhat is shown?",
        "media": [{"modality": "image", "data": pending, "is_embedding": False}],
        "content_parts": [{"type": "image", "media_index": 0}, "What is shown?"],
    }
    try:
        prompt = apply_chat_template(
            model_type="deepseek_v41",
            tokenizer=DeepseekV4Tokenizer(_DummyTokenizer()),
            processor=None,
            conversation=[message],
            add_generation_prompt=True,
            mm_placeholder_counts=[{"<｜deepseek_image｜>": 1}],
            chat_template_kwargs={"thinking": False},
        )
        assert prompt == (
            "<｜begin▁of▁sentence｜><｜User｜><｜deepseek_image｜>\n\nWhat is shown?"
            "<｜Assistant｜></think>"
        )
        assert message["media"][0]["data"] is pending
    finally:
        pending.close()


def test_deepseek_v4_tools_argument_joins_the_leading_system_message():
    """Tools render on the leading system or developer message, after its content."""
    tokenizer = DeepseekV4Tokenizer(_DummyTokenizer())
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search",
                "parameters": {"type": "object"},
            },
        }
    ]

    for role in ("system", "developer"):
        conversation = [{"role": role, "content": "Be brief."}, {"role": "user", "content": "hi"}]

        prompt = tokenizer.apply_chat_template(conversation, tools=tools, tokenize=False)

        assert prompt.count("## Tools") == 1
        assert prompt.index("Be brief.") < prompt.index("## Tools")
        assert "tools" not in conversation[0]
