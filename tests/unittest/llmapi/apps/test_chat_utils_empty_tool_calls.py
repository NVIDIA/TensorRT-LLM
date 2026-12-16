# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tensorrt_llm.serve.chat_utils import _parse_assistant_message_content

pytestmark = pytest.mark.cpu_only


def test_parse_assistant_message_drops_empty_tool_calls_list():
    message = {"role": "assistant", "content": "Four.", "tool_calls": []}
    parsed = _parse_assistant_message_content(message)
    assert "tool_calls" not in parsed


def test_parse_assistant_message_drops_empty_tool_calls_iterator():
    message = {"role": "assistant", "content": "Four.", "tool_calls": iter([])}
    parsed = _parse_assistant_message_content(message)
    assert "tool_calls" not in parsed
    assert message["tool_calls"] == []


def test_parse_assistant_message_keeps_nonempty_tool_calls():
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'},
    }
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    parsed = _parse_assistant_message_content(message)
    assert len(parsed["tool_calls"]) == 1
    assert parsed["tool_calls"][0]["function"]["name"] == "add"
    assert parsed["tool_calls"][0]["function"]["arguments"] == {"a": 1, "b": 2}
