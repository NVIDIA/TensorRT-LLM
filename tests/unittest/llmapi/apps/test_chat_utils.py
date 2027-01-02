# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import inspect
import json
import os
import re
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch
from blake3 import blake3

from tensorrt_llm.inputs import MultimodalDataTracker, media_io
from tensorrt_llm.inputs.media_io import AudioMediaIO, VideoMediaIO
from tensorrt_llm.inputs.multimodal import MultimodalServerConfig
from tensorrt_llm.inputs.registry import MULTIMODAL_PLACEHOLDER_REGISTRY
from tensorrt_llm.inputs.utils import load_base64_tensor_sized, retrieve_multimodal_placeholder
from tensorrt_llm.serve import chat_utils as _chat_utils
from tensorrt_llm.serve.chat_utils import (
    _make_media_io,
    load_chat_template,
    parse_chat_message_content,
    parse_chat_message_content_part,
    parse_chat_messages_coroutines,
)

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def mock_mm_data_tracker():
    """Create a mock MultimodalDataTracker for testing."""
    return MagicMock()


class TestParseAssistantMessages:
    """Test suite for assistant role messages."""

    @pytest.mark.parametrize("content", [None, "Hello, how can I help you?"])
    def test_assistant_message_no_tool_calls(
        self,
        mock_mm_data_tracker,
        content,
    ):
        """Test parsing an assistant message with simple string content."""
        message = {"role": "assistant", "content": content}

        result = parse_chat_message_content(message, mock_mm_data_tracker)

        assert result["role"] == "assistant"
        assert result["content"] == (content or "")
        assert result["media"] == []
        assert "tool_calls" not in result

    @pytest.mark.parametrize(
        "arguments",
        [
            # JSON string.
            '{"location": "San Francisco", "unit": "celsius"}',
            # Python dict.
            {"location": "San Francisco", "unit": "celsius"},
        ],
    )
    def test_assistant_message_with_tool_calls_string_arguments(
        self, mock_mm_data_tracker, arguments
    ):
        """Test parsing an assistant message with tool calls where arguments are JSON strings."""
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": arguments,
                    },
                }
            ],
        }

        result = parse_chat_message_content(message, mock_mm_data_tracker)

        assert result == {
            "role": "assistant",
            "content": "",
            "media": [],
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": {"location": "San Francisco", "unit": "celsius"},
                    },
                }
            ],
        }

    def test_assistant_message_with_empty_tool_arguments(self, mock_mm_data_tracker):
        """Test parsing an assistant message with tool calls that have no arguments."""
        message = {
            "role": "assistant",
            "content": "Foobar",
            "tool_calls": [
                {
                    "id": "call_789",
                    "type": "function",
                    "function": {"name": "get_current_time", "arguments": None},
                }
            ],
        }

        result = parse_chat_message_content(message, mock_mm_data_tracker)

        expected = {
            "role": "assistant",
            "content": "Foobar",
            "media": [],
            "tool_calls": [
                {
                    "id": "call_789",
                    "type": "function",
                    "function": {"name": "get_current_time", "arguments": {}},
                }
            ],
        }
        assert result == expected

    def test_assistant_message_tool_call_missing_function(self, mock_mm_data_tracker) -> None:
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_123", "type": "function"}],
        }

        with pytest.raises(ValueError, match=r"tool_calls\[0\]\.function is required"):
            parse_chat_message_content(message, mock_mm_data_tracker)

    def test_assistant_message_tool_call_invalid_json_arguments(self, mock_mm_data_tracker) -> None:
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "not json {",
                    },
                }
            ],
        }

        with pytest.raises(
            ValueError,
            match=r"tool_calls\[0\]\.function\.arguments must be valid JSON",
        ):
            parse_chat_message_content(message, mock_mm_data_tracker)

    @pytest.mark.parametrize(
        ("arguments", "match"),
        [
            ("", r"tool_calls\[0\]\.function\.arguments must be valid JSON"),
            ("[]", r"tool_calls\[0\]\.function\.arguments must be a JSON object"),
            ("0", r"tool_calls\[0\]\.function\.arguments must be a JSON object"),
        ],
    )
    def test_assistant_message_tool_call_rejects_non_object_json_arguments(
        self, mock_mm_data_tracker, arguments, match
    ) -> None:
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": arguments,
                    },
                }
            ],
        }

        with pytest.raises(ValueError, match=match):
            parse_chat_message_content(message, mock_mm_data_tracker)

    @pytest.mark.parametrize(
        "function_value",
        [None, 123, "hi", ["a", "b"]],
    )
    def test_assistant_message_tool_call_non_object_function(
        self, mock_mm_data_tracker, function_value
    ) -> None:
        # A present-but-non-object `function` must raise a clean ValueError (HTTP 400) rather than
        # an opaque TypeError/ValueError from dict() coercion.
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "x", "type": "function", "function": function_value}],
        }

        with pytest.raises(ValueError, match=r"tool_calls\[0\]\.function"):
            parse_chat_message_content(message, mock_mm_data_tracker)

    @pytest.mark.parametrize("tool_call", [123, "foo", None])
    def test_assistant_message_tool_call_non_object_item(
        self, mock_mm_data_tracker, tool_call
    ) -> None:
        """A tool_call that is not an object must raise a clean ValueError."""
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [tool_call],
        }

        with pytest.raises(ValueError, match=r"tool_calls\[0\]"):
            parse_chat_message_content(message, mock_mm_data_tracker)

    def test_assistant_message_tool_call_preserves_extra_fields(self, mock_mm_data_tracker) -> None:
        # Extra fields and omitted optional id/type are preserved through the lenient fallback
        # validation (the tau2-bench leniency).
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    # No `id`/`type`; an arbitrary extra field.
                    "index": 0,
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "NYC"}',
                        "extra": "kept",
                    },
                }
            ],
        }

        result = parse_chat_message_content(message, mock_mm_data_tracker)

        assert result["tool_calls"] == [
            {
                "index": 0,
                "function": {
                    "name": "get_weather",
                    "arguments": {"location": "NYC"},
                    "extra": "kept",
                },
            }
        ]

    def test_assistant_message_with_multiple_tool_calls(self, mock_mm_data_tracker):
        """Test parsing an assistant message with multiple tool calls."""
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"location": "New York"}'},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": {"timezone": "EST"}},
                },
                {"id": "call_3", "type": "function", "function": {"name": "no_args_function"}},
            ],
        }

        result = parse_chat_message_content(message, mock_mm_data_tracker)

        expected = {
            "role": "assistant",
            "content": "",
            "media": [],
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"location": "New York"}},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": {"timezone": "EST"}},
                },
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {"name": "no_args_function", "arguments": {}},
                },
            ],
        }
        assert result == expected

    @pytest.mark.parametrize(
        "message_extra_fields, expected_reasoning",
        [
            # reasoning field is used directly.
            ({"reasoning": "Let me think step by step..."}, "Let me think step by step..."),
            # reasoning field falls back to reasoning_content.
            ({"reasoning_content": "Let me think step by step..."}, "Let me think step by step..."),
            # reasoning takes priority over reasoning_content.
            (
                {"reasoning": "Primary reasoning.", "reasoning_content": "Fallback reasoning."},
                "Primary reasoning.",
            ),
            # Neither field provided -> key absent.
            ({}, None),
        ],
    )
    def test_assistant_message_reasoning(
        self, mock_mm_data_tracker, message_extra_fields, expected_reasoning
    ):
        """Test parsing assistant messages with various reasoning field combinations."""
        message = {"role": "assistant", "content": "The answer is 42.", **message_extra_fields}

        result = parse_chat_message_content(message, mock_mm_data_tracker)

        assert result["role"] == "assistant"
        assert result["content"] == "The answer is 42."
        assert result["media"] == []
        assert result.get("reasoning_content", None) == expected_reasoning

    def test_assistant_message_with_reasoning_and_tool_calls(self, mock_mm_data_tracker):
        """Test parsing an assistant message with both reasoning and tool calls."""
        message = {
            "role": "assistant",
            "content": None,
            "reasoning_content": "I need to check the weather.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                }
            ],
        }

        result = parse_chat_message_content(message, mock_mm_data_tracker)

        assert result["reasoning_content"] == "I need to check the weather."
        assert len(result["tool_calls"]) == 1
        assert result["tool_calls"][0]["function"]["arguments"] == {"city": "NYC"}


class TestParseToolMessages:
    """Test suite for tool role messages."""

    @pytest.mark.parametrize("content", ["The weather in San Francisco is 72°F and sunny.", None])
    def test_tool_message_with_tool_call_id(self, mock_mm_data_tracker, content):
        """Test parsing a tool message with tool_call_id."""
        message = {"role": "tool", "content": (content or ""), "tool_call_id": "call_123"}

        result = parse_chat_message_content(message, mock_mm_data_tracker)

        expected = {**message, "media": []}
        assert result == expected

    def test_tool_message_without_tool_call_id(self, mock_mm_data_tracker):
        """Test parsing a tool message without tool_call_id."""
        message = {
            "role": "tool",
            "content": "Database query completed successfully.",
        }

        result = parse_chat_message_content(message, mock_mm_data_tracker)

        expected = {**message, "media": []}
        assert result == expected


# ruff: noqa: E501
TEMPLATE_CHATML = """{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content']}}{% if (loop.last and add_generation_prompt) or not loop.last %}{{ '<|im_end|>' + '\\n'}}{% endif %}{% endfor %}
{% if add_generation_prompt and messages[-1]['role'] != 'assistant' %}{{ '<|im_start|>assistant\\n' }}{% endif %}"""


@pytest.fixture
def chat_template_path(tmp_path):
    """Return the path to the chat template."""
    temp_file_path = tmp_path / "chat_template.jinja"
    with open(temp_file_path, "w") as f:
        f.write(TEMPLATE_CHATML)
    return temp_file_path


class TestLoadChatTemplate:
    """Test suite for loading chat templates."""

    def test_load_chat_template_from_path(self, chat_template_path):
        """Test loading a chat template from a path."""
        template = load_chat_template(chat_template_path)
        assert template == TEMPLATE_CHATML

    def test_load_chat_template_from_string(self):
        """Test loading a chat template from a string."""
        text = "Hello, how can I help you?"
        template = load_chat_template(text, is_literal=True)
        assert template == text

    def test_load_chat_template_from_none(self):
        """Test loading a chat template from None."""
        template = load_chat_template(None)
        assert template is None

    def test_load_chat_template_from_path_with_invalid_path(self):
        """Test loading a chat template from a path with an invalid path."""
        with pytest.raises(ValueError, match="looks like a file path"):
            load_chat_template("invalid/path/to/chat_template.jinja")

    def test_jinjalike_literal(self):
        """Test loading a chat template from a jinja-like string."""
        template = "{{ messages }}"
        template_content = load_chat_template(template)
        assert template_content == template


_MM_MODEL_TYPE = "qwen3_vl"
_IMG_PLACEHOLDER = MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholder(
    model_type=_MM_MODEL_TYPE, modality="image"
)
_VIDEO_PLACEHOLDER = MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholder(
    model_type=_MM_MODEL_TYPE, modality="video"
)


def _expected_item(modality: str, index: int) -> dict:
    """Build an expected ``item_order`` entry, mirroring ``add_data``.

    ``add_data`` records the placeholder produced for each item, formatting the
    modality template with a 1-based running count that equals ``index + 1`` on
    the data (non-embedding) path exercised by these tests.
    """
    return {
        "modality": modality,
        "index": index,
        "placeholder": retrieve_multimodal_placeholder(_MM_MODEL_TYPE, modality, index + 1),
    }


class TestMultimodalPlaceholderCounts:
    """Verify per-message multimodal placeholder counts.

    Regression test: previously, image/video counts leaked between messages,
    causing later text-only messages to report stale placeholder counts.
    """

    @pytest.mark.parametrize(
        "messages, expected_mm_placeholder_counts",
        [
            # Case #1: 2 messages with 1 image each, 3rd message is text-only.
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What's in this image?"},
                            {"type": "image_url", "image_url": {"url": "foo"}},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "And this one?"},
                            {"type": "image_url", "image_url": {"url": "bar"}},
                        ],
                    },
                    {"role": "user", "content": "No image here, just text"},
                ],
                [{_IMG_PLACEHOLDER: 1}, {_IMG_PLACEHOLDER: 1}, {}],
            ),
            # Case #2: first and last message have one image each, 2nd is text-only.
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What's in this image?"},
                            {"type": "image_url", "image_url": {"url": "foo"}},
                        ],
                    },
                    {"role": "user", "content": "No image here, just text"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "And this one?"},
                            {"type": "image_url", "image_url": {"url": "bar"}},
                        ],
                    },
                ],
                [{_IMG_PLACEHOLDER: 1}, {}, {_IMG_PLACEHOLDER: 1}],
            ),
            # Case #3: 1st message with several images, 2nd without any, 3rd with a video.
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What do these images have in common?"},
                            {"type": "image_url", "image_url": {"url": "foo1"}},
                            {"type": "image_url", "image_url": {"url": "foo2"}},
                            {"type": "image_url", "image_url": {"url": "foo3"}},
                        ],
                    },
                    {"role": "user", "content": "No image here, just text"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe the image and the video."},
                            {"type": "image_url", "image_url": {"url": "bar"}},
                            {"type": "video_url", "video_url": {"url": "baz"}},
                        ],
                    },
                ],
                [{_IMG_PLACEHOLDER: 3}, {}, {_IMG_PLACEHOLDER: 1, _VIDEO_PLACEHOLDER: 1}],
            ),
            # Case #4: 1st message with image and video, 2nd with several videos, last is text-only.
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe the image and the video."},
                            {"type": "image_url", "image_url": {"url": "bar"}},
                            {"type": "video_url", "video_url": {"url": "baz"}},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What do these videos have in common?"},
                            {"type": "video_url", "video_url": {"url": "foo1"}},
                            {"type": "video_url", "video_url": {"url": "foo2"}},
                            {"type": "video_url", "video_url": {"url": "foo3"}},
                        ],
                    },
                    {"role": "user", "content": "No image here, just text"},
                ],
                [{_IMG_PLACEHOLDER: 1, _VIDEO_PLACEHOLDER: 1}, {_VIDEO_PLACEHOLDER: 3}, {}],
            ),
        ],
    )
    def test_per_message_counts(self, messages, expected_mm_placeholder_counts):
        # Use a real class so that `type(config).model_type` (a class-attribute
        # lookup in the production code) resolves correctly.
        class _StubConfig:
            model_type = _MM_MODEL_TYPE

        mock_config = _StubConfig()

        _, _, mm_placeholder_counts, _ = parse_chat_messages_coroutines(messages, mock_config, None)

        assert mm_placeholder_counts == expected_mm_placeholder_counts


class TestMmItemOrderReturn:
    """Tests for the ``mm_item_order`` return element.

    The 4th tuple element from ``parse_chat_messages_coroutines`` is the
    ``MultimodalDataTracker.item_order()`` manifest, indexed within modality
    in content-parts order. Each entry carries ``modality``, ``index`` and the
    ``placeholder`` string recorded by ``add_data``.
    """

    @pytest.mark.parametrize(
        "messages, expected",
        [
            # Mixed image+video+image within one message: proves both
            # content-parts order preservation (image, video, image) and
            # per-modality index advance (image indices 0, 1; video 0).
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "a"}},
                            {"type": "video_url", "video_url": {"url": "b"}},
                            {"type": "image_url", "image_url": {"url": "c"}},
                        ],
                    }
                ],
                [
                    _expected_item("image", 0),
                    _expected_item("video", 0),
                    _expected_item("image", 1),
                ],
            ),
            # Items spanning multiple messages: indices accumulate across
            # messages, not per-message.
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "a"}},
                        ],
                    },
                    {"role": "assistant", "content": "ok"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "video_url", "video_url": {"url": "b"}},
                            {"type": "image_url", "image_url": {"url": "c"}},
                        ],
                    },
                ],
                [
                    _expected_item("image", 0),
                    _expected_item("video", 0),
                    _expected_item("image", 1),
                ],
            ),
        ],
    )
    def test_item_order(self, messages: list, expected: list) -> None:
        class _StubConfig:
            model_type = _MM_MODEL_TYPE

        _, _, _, item_order = parse_chat_messages_coroutines(messages, _StubConfig(), None)
        assert item_order == expected

    def test_item_order_regroups_modalities_within_each_message(self) -> None:
        # The Nemotron-H template emits image, then video, within each message.
        messages = [
            {"role": "user", "content": [{"type": "video_url", "video_url": {"url": "a"}}]},
            {"role": "assistant", "content": "ok"},
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": "b"}},
                    {"type": "image_url", "image_url": {"url": "c"}},
                ],
            },
        ]
        conversation, _, _, item_order = parse_chat_messages_coroutines(
            messages, None, model_type_override="NemotronH_Nano_VL_V2"
        )
        assert [(e["modality"], e["index"]) for e in item_order] == [
            ("video", 0),
            ("image", 0),
            ("video", 1),
        ]
        # Each message gets the placeholders of its own items.
        placeholders = [e["placeholder"] for e in item_order]
        assert conversation[0]["content"].count(placeholders[0]) == 1
        assert placeholders[1] not in conversation[0]["content"]
        assert placeholders[1] in conversation[2]["content"]


_TEXT_ONLY_MODEL_TYPE = "glm_moe_dsa"
_IMAGE_URL = "data:image/png;base64,iVBORw0KGgo="
_IMAGE_PART = {"type": "image_url", "image_url": {"url": _IMAGE_URL}}


def _parse_for(model_type: str, messages: list) -> tuple:
    """Parse ``messages`` for ``model_type``, leaving any media unloaded."""
    config = type("_StubConfig", (), {"model_type": model_type})()
    conversation, mm_coroutine, placeholder_counts, item_order = parse_chat_messages_coroutines(
        messages, config, None, resolve_media=False
    )
    asyncio.run(mm_coroutine)
    return conversation, placeholder_counts, item_order


def _ending_in_tool_result(*parts) -> list:
    """A conversation whose last message is a tool result made of ``parts``."""
    return [
        {"role": "user", "content": "Show me the plot."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "view_image", "arguments": '{"path": "plot.png"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": list(parts)},
    ]


class TestMediaTheModelCannotTake:
    """Media of a modality the model registers no placeholder for.

    In a tool result it is replaced by a note, because the client sends the tool result again
    with every later request of the conversation. Anywhere else it is refused with the reason.
    """

    def test_a_tool_result_image_becomes_a_note_for_a_text_only_model(self):
        conversation, placeholder_counts, item_order = _parse_for(
            _TEXT_ONLY_MODEL_TYPE,
            _ending_in_tool_result({"type": "text", "text": "plot.png"}, _IMAGE_PART),
        )
        assert conversation[-1] == {
            "role": "tool",
            "content": "plot.png\n[image omitted: this model accepts text only]",
            "media": [],
            "tool_call_id": "call_1",
        }
        assert placeholder_counts == [{}, {}, {}]
        assert item_order == []

    @pytest.mark.parametrize(
        "part, modality",
        [
            (_IMAGE_PART, "image"),
            ({"type": "image_embeds", "image_embeds": {"data": "AAAA"}}, "image"),
            ({"type": "video_url", "video_url": {"url": "http://x/clip.mp4"}}, "video"),
            ({"type": "audio_url", "audio_url": {"url": "http://x/clip.wav"}}, "audio"),
            ({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}, "audio"),
        ],
        ids=["image_url", "image_embeds", "video_url", "audio_url", "input_audio"],
    )
    def test_every_media_part_of_a_tool_result_becomes_a_note(self, part, modality):
        conversation, _, _ = _parse_for(_TEXT_ONLY_MODEL_TYPE, _ending_in_tool_result(part))
        assert conversation[-1]["content"] == f"[{modality} omitted: this model accepts text only]"
        assert conversation[-1]["media"] == []

    def test_a_tool_result_keeps_media_the_model_takes(self):
        conversation, placeholder_counts, item_order = _parse_for(
            _MM_MODEL_TYPE,
            _ending_in_tool_result({"type": "text", "text": "plot.png"}, _IMAGE_PART),
        )
        assert [media["modality"] for media in conversation[-1]["media"]] == ["image"]
        assert "omitted" not in conversation[-1]["content"]
        assert placeholder_counts[-1] == {_IMG_PLACEHOLDER: 1}
        assert item_order == [_expected_item("image", 0)]

    def test_the_note_names_the_modality_a_multimodal_model_lacks(self):
        audio = {"type": "audio_url", "audio_url": {"url": "http://x/clip.wav"}}
        conversation, _, _ = _parse_for(_MM_MODEL_TYPE, _ending_in_tool_result(audio))
        assert conversation[-1]["content"] == (
            "[audio omitted: this model does not accept audio input]"
        )

    @pytest.mark.parametrize("role", ["user", "assistant"])
    def test_media_outside_a_tool_result_is_refused_with_the_reason(self, role):
        message = {
            "role": role,
            "content": [{"type": "text", "text": "What is this?"}, _IMAGE_PART],
        }
        with pytest.raises(
            ValueError,
            match=r"carries image input, but this model accepts text only "
            r"\(model type 'glm_moe_dsa'\)",
        ):
            _parse_for(_TEXT_ONLY_MODEL_TYPE, [message])

    def test_the_warning_is_logged_once_however_often_it_applies(self):
        logger = _chat_utils.logger
        with (
            patch.object(logger, "_appeared_keys", set()),
            patch.object(logger, "log") as log,
        ):
            for _ in range(3):
                _parse_for(_TEXT_ONLY_MODEL_TYPE, _ending_in_tool_result(_IMAGE_PART, _IMAGE_PART))
        emitted = [call for call in log.call_args_list if "tool result" in str(call)]
        assert len(emitted) == 1

    def test_unsupported_media_loader_coroutine_is_closed(self):
        async def _load_image():
            return "decoded"

        tool_coro = _load_image()
        note = _chat_utils._media_or_note(
            "tool", {"modality": "image", "data": tool_coro}, _TEXT_ONLY_MODEL_TYPE
        )
        assert note == "[image omitted: this model accepts text only]"
        assert inspect.getcoroutinestate(tool_coro) == inspect.CORO_CLOSED

        user_coro = _load_image()
        with pytest.raises(ValueError, match="carries image input"):
            _chat_utils._media_or_note(
                "user", {"modality": "image", "data": user_coro}, _TEXT_ONLY_MODEL_TYPE
            )
        assert inspect.getcoroutinestate(user_coro) == inspect.CORO_CLOSED

    def test_earlier_media_coroutines_closed_when_later_part_or_message_refused(self):
        created: list = []

        def _fake_parse(part, tracker):
            if part.get("type") == "text":
                return part["text"]
            modality = "image" if part["type"] == "image_url" else "audio"

            async def _load():
                return modality

            coro = _load()
            created.append(coro)
            return {"modality": modality, "data": coro, "is_embedding": False}

        audio = {"type": "audio_url", "audio_url": {"url": "http://x/clip.wav"}}
        same_msg = [{"role": "user", "content": [_IMAGE_PART, audio]}]
        across_msgs = [
            {"role": "user", "content": [_IMAGE_PART]},
            {"role": "user", "content": [audio]},
        ]
        with patch.object(_chat_utils, "parse_chat_message_content_part", side_effect=_fake_parse):
            for messages in (same_msg, across_msgs):
                created.clear()
                with pytest.raises(ValueError, match="carries audio input"):
                    _parse_for(_MM_MODEL_TYPE, messages)
                assert len(created) == 2
                assert all(inspect.getcoroutinestate(c) == inspect.CORO_CLOSED for c in created)


class TestParseChatMessageContentPart:
    """Unit tests for parse_chat_message_content_part."""

    @pytest.fixture
    def mm_tracker(self):
        return MultimodalDataTracker(model_type="dummy")

    def test_string_input_returned_directly(self, mm_tracker):
        assert parse_chat_message_content_part("hello world", mm_tracker) == "hello world"

    def test_text_part_returns_string(self, mm_tracker):
        result = parse_chat_message_content_part({"type": "text", "text": "hello"}, mm_tracker)
        assert result == "hello"

    @pytest.mark.parametrize(
        "part",
        [
            # Missing image_url key → url resolves to None.
            {"type": "image_url"},
            # Present but empty image_url dict → url resolves to None.
            {"type": "image_url", "image_url": {}},
            {"type": "video_url"},
            {"type": "audio_url"},
        ],
    )
    def test_missing_url_content_returns_none(self, mm_tracker, part):
        """Parts whose URL resolves to None are skipped silently (no exception)."""
        assert parse_chat_message_content_part(part, mm_tracker) is None

    def test_non_string_type_raises_value_error(self, mm_tracker):
        with pytest.raises(ValueError, match="Invalid 'type' field"):
            parse_chat_message_content_part({"type": 42}, mm_tracker)

    def test_unknown_string_type_raises_not_implemented(self, mm_tracker):
        with pytest.raises(NotImplementedError):
            parse_chat_message_content_part({"type": "future_modality"}, mm_tracker)

    @pytest.mark.parametrize(
        "part, expected_modality, expected_is_embedding",
        [
            (
                {"type": "image_url", "image_url": {"url": "http://x/img.png"}},
                "image",
                False,
            ),
            (
                {"type": "video_url", "video_url": {"url": "http://x/vid.mp4"}},
                "video",
                False,
            ),
            (
                {"type": "audio_url", "audio_url": {"url": "http://x/aud.wav"}},
                "audio",
                False,
            ),
            (
                {"type": "image_embeds", "image_embeds": {"data": "AAAA"}},
                "image",
                True,
            ),
            (
                {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
                "audio",
                False,
            ),
        ],
    )
    def test_media_part_returns_correct_multimodal_data(
        self, mm_tracker, part, expected_modality, expected_is_embedding
    ):
        """Each media part type returns MultimodalData with the right modality and is_embedding."""
        result = parse_chat_message_content_part(part, mm_tracker)
        assert result is not None
        assert result["modality"] == expected_modality
        assert result["is_embedding"] == expected_is_embedding

    @pytest.mark.parametrize(
        "part",
        [
            # Missing data key entirely.
            {"type": "input_audio", "input_audio": {"format": "wav"}},
            # Explicit empty string.
            {"type": "input_audio", "input_audio": {"data": "", "format": "wav"}},
            # Explicit None.
            {"type": "input_audio", "input_audio": {"data": None, "format": "wav"}},
        ],
    )
    def test_input_audio_bad_data_raises_value_error(self, mm_tracker, part):
        with pytest.raises(ValueError, match="non-empty 'data' field"):
            parse_chat_message_content_part(part, mm_tracker)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("grid", [None, [1, 4, 6]])
    async def test_image_embeds_part_keeps_image_grid(self, mm_tracker, grid):
        import base64
        import io

        import torch

        embeds = torch.ones(6, 4)
        with io.BytesIO() as buf:
            torch.save(embeds, buf)
            image_embeds = {"data": base64.b64encode(buf.getvalue()).decode("ascii")}
        if grid is not None:
            image_embeds["image_grid_thw"] = grid
        part = {"type": "image_embeds", "image_embeds": image_embeds}

        item = await parse_chat_message_content_part(part, mm_tracker)["data"]

        if grid is None:
            torch.testing.assert_close(item, embeds)
        else:
            assert item["image_grid_thw"] == grid
            torch.testing.assert_close(item["mm_embeddings"], embeds)


class TestMakeMediaIo:
    """_make_media_io constructs correctly-configured MediaIO instances."""

    def test_server_only_used_when_request_absent(self):
        server = MultimodalServerConfig(media_io_kwargs={"video": {"num_frames": 8, "fps": 1}})
        io = _make_media_io("video", server, None)
        assert isinstance(io, VideoMediaIO)
        assert io._num_frames == 8
        assert io._fps == 1

    @pytest.mark.parametrize(
        ("flags", "key"),
        [
            ([], "format"),
            (["--grpc", "--grpc-protocol", "openengine"], "format"),
            (["--enable_visual_gen"], "format"),
            (["--enable_visual_gen"], "device"),
        ],
    )
    def test_server_flag_rejects_representation(self, tmp_path, flags, key):
        from click.testing import CliRunner

        from tensorrt_llm.commands.serve import serve

        result = CliRunner().invoke(
            serve, [str(tmp_path), *flags, "--media_io_kwargs", json.dumps({"video": {key: None}})]
        )
        assert result.exit_code == 2
        assert f"media_io_kwargs.video.{key}" in result.output

    # 1900 is cv2.CAP_FFMPEG; None makes the loader read a tempfile.
    @pytest.mark.parametrize("backend", [None, 1900], ids=["tempfile", "stream"])
    @pytest.mark.parametrize(
        ("server_kwargs", "enabled"),
        [(None, False), ({"video": {"enable_fast_seek": True}}, True)],
        ids=["unset", "server_on"],
    )
    def test_server_fast_seek_reaches_video_loader(self, server_kwargs, enabled, backend):
        """Fast seek is off unless the server's --media_io_kwargs turns it on."""
        io = _make_media_io("video", MultimodalServerConfig(media_io_kwargs=server_kwargs), None)
        with (
            patch.object(media_io, "_select_cv2_stream_buffered_backend", return_value=backend),
            patch.object(media_io, "_load_video_by_cv2") as load,
        ):
            io.load_bytes(b"video")
        assert load.call_args.kwargs["enable_fast_seek"] is enabled

    def test_fast_seek_must_be_a_boolean(self):
        """The JSON string "false" is truthy, so it must not turn the seek on."""
        with pytest.raises(
            ValueError, match=r"media_io_kwargs\.video\.enable_fast_seek must be a boolean"
        ):
            MultimodalServerConfig(media_io_kwargs={"video": {"enable_fast_seek": "false"}})

    def test_other_modalities_fall_back_to_server(self):
        server = MultimodalServerConfig(media_io_kwargs={"video": {"fps": 4}})
        io = _make_media_io("video", server, {"audio": {}})
        assert isinstance(io, VideoMediaIO)
        assert io._fps == 4

    def test_video_num_frames_override_drops_server_fps(self):
        """Overriding only `num_frames` drops the server's `fps` so the loader's built-in is used."""
        server = MultimodalServerConfig(media_io_kwargs={"video": {"num_frames": 8, "fps": 1}})
        request = {"video": {"num_frames": 32}}
        io = _make_media_io("video", server, request)
        assert isinstance(io, VideoMediaIO)
        assert io._num_frames == 32
        assert io._fps == 30  # default, not the server's overridden value


class TestMediaIoKwargsLoaderForwarding:
    """Resolved kwargs reach the per-modality loaders."""

    @pytest.fixture
    def mm_tracker_factory(self):
        def _make(server_kwargs=None, request_kwargs=None):
            return MultimodalDataTracker(
                model_type="dummy",
                multimodal_server_config=MultimodalServerConfig(media_io_kwargs=server_kwargs),
                request_media_io_kwargs=request_kwargs,
            )

        return _make

    def test_io_constructed_with_resolved_kwargs(self, mm_tracker_factory):
        """Merged kwargs are baked into the MediaIO instance, not forwarded as call-time args."""
        tracker = mm_tracker_factory(
            server_kwargs={"video": {"num_frames": 8, "extract_audio": True}},
            request_kwargs={"video": {"num_frames": 4}},
        )
        part = {"type": "video_url", "video_url": {"url": "v"}}

        captured = []
        original = _chat_utils._make_media_io

        def spy(*args, **kwargs):
            io = original(*args, **kwargs)
            captured.append(io)
            return io

        with patch.object(_chat_utils, "_make_media_io", side_effect=spy):
            parse_chat_message_content_part(part, tracker)["data"].close()

        assert len(captured) == 1
        assert isinstance(captured[0], VideoMediaIO)
        assert captured[0]._num_frames == 4
        assert captured[0]._extract_audio is True

    @pytest.mark.asyncio
    async def test_input_audio_synthesizes_data_url(self, mm_tracker_factory):
        """`input_audio` is rebuilt as a `data:` URL and routed through `async_load`."""
        tracker = mm_tracker_factory(
            server_kwargs=None,
            request_kwargs=None,
        )
        part = {
            "type": "input_audio",
            "input_audio": {"data": "AAAA", "format": "wav"},
        }
        with patch.object(AudioMediaIO, "async_load", new_callable=AsyncMock) as mock_load:
            result = parse_chat_message_content_part(part, tracker)
            await result["data"]
        mock_load.assert_called_once_with("data:audio/wav;base64,AAAA")


class TestChatCompletionRequestSchemaValidation:
    """Tests that ChatCompletionRequest pydantic schema accepts valid payloads.

    Regression tests for NVBUG 6143579: multi-turn messages with
    reasoning_content and content: null were rejected by the schema.
    """

    def test_reasoning_content_with_null_content_and_tool_calls(self):
        """Round-tripping an assistant message with reasoning_content.

        content: null must be accepted (OpenAI spec allows null content
        when tool_calls is present).
        """
        from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest

        payload = {
            "model": "test-model",
            "messages": [
                {"role": "system", "content": "You are a coding assistant."},
                {"role": "user", "content": "List files."},
                {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "User wants me to list files.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read", "arguments": '{"path":"/tmp"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "a.txt"},
                {"role": "user", "content": "thanks"},
            ],
            "max_tokens": 16,
        }

        request = ChatCompletionRequest(**payload)
        assert len(request.messages) == 5

    def test_reasoning_field_with_null_content(self):
        """The 'reasoning' field name (OpenAI SDK style) with content: null.

        Should be accepted since CustomChatCompletionMessageParam allows
        extra fields and content: null.
        """
        from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest

        payload = {
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "hello"},
                {
                    "role": "assistant",
                    "content": None,
                    "reasoning": "Let me think about this.",
                },
            ],
        }

        request = ChatCompletionRequest(**payload)
        assert len(request.messages) == 2

    def test_null_content_without_reasoning_fields(self):
        """Plain assistant message with content: null and no reasoning fields.

        Valid per OpenAI spec for tool_calls messages.
        """
        from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest

        payload = {
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "What's the weather?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "72F sunny"},
            ],
        }

        request = ChatCompletionRequest(**payload)
        assert len(request.messages) == 3


class TestRequestLocalMediaPaths:
    """Local media references in a request are read only from the allowed directory."""

    _ENV = "TRTLLM_MEDIA_ALLOWED_INPUT_DIR"

    @pytest.fixture
    def media_dirs(self, tmp_path):
        from PIL import Image

        allowed = tmp_path / "allowed"
        other = tmp_path / "other"
        allowed.mkdir()
        other.mkdir()
        for directory in (allowed, other):
            Image.new("RGB", (8, 8), (0, 128, 255)).save(directory / "img.png")
        (allowed / "notes.txt").write_text("text")
        (allowed / "link.png").symlink_to(other / "img.png")
        return allowed, other

    @staticmethod
    async def _load(url: str, kind: str = "image_url", processor: object | None = None) -> Any:
        tracker = MultimodalDataTracker(model_type="dummy", processor=processor)
        part = {"type": kind, kind: {"url": url}}
        loaded = await parse_chat_message_content_part(part, tracker)["data"]
        # The chat loader returns an image with the digest of its encoded bytes.
        return getattr(loaded, "image", loaded)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("form", ["file_uri", "bare_path"])
    async def test_refused_without_allowed_directory(self, monkeypatch, media_dirs, form):
        monkeypatch.delenv(self._ENV, raising=False)
        path = media_dirs[0] / "img.png"
        url = f"file://{path}" if form == "file_uri" else str(path)
        with pytest.raises(ValueError, match="Local media paths are not accepted"):
            await self._load(url)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["image_url", "video_url", "audio_url"])
    async def test_refused_for_every_media_part(self, monkeypatch, media_dirs, kind):
        monkeypatch.delenv(self._ENV, raising=False)
        with pytest.raises(ValueError, match="Local media paths are not accepted"):
            await self._load(str(media_dirs[0] / "img.png"), kind=kind)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("form", ["file_uri", "bare_path"])
    async def test_loaded_inside_allowed_directory(self, monkeypatch, media_dirs, form):
        allowed, _ = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        path = allowed / "img.png"
        url = f"file://{path}" if form == "file_uri" else str(path)
        image = await self._load(url)
        assert image.size == (8, 8)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "relative",
        ["../other/img.png", "link.png", "missing.png"],
        ids=["parent_dir", "symlink_out", "missing"],
    )
    async def test_paths_resolving_outside_refused(self, monkeypatch, media_dirs, relative):
        allowed, _ = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        url = f"file://{allowed}/{relative}"
        if relative == "missing.png":
            with pytest.raises(ValueError, match="could not be read"):
                await self._load(url)
        else:
            with pytest.raises(ValueError, match="Local media paths are not accepted"):
                await self._load(url)

    @pytest.mark.asyncio
    async def test_other_directory_refused(self, monkeypatch, media_dirs):
        allowed, other = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        with pytest.raises(ValueError, match="Local media paths are not accepted"):
            await self._load(str(other / "img.png"))

    @pytest.mark.asyncio
    async def test_non_regular_file_refused(self, monkeypatch, media_dirs):
        allowed, _ = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        with pytest.raises(ValueError, match="not a regular file"):
            await self._load(f"file://{allowed}")

    @pytest.mark.asyncio
    async def test_remote_file_host_refused(self, monkeypatch, media_dirs):
        allowed, _ = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        with pytest.raises(ValueError, match="Local media paths are not accepted"):
            await self._load(f"file://otherhost{allowed}/img.png")

    @pytest.mark.asyncio
    async def test_data_url_unaffected(self, monkeypatch):
        import base64
        import io

        from PIL import Image

        monkeypatch.delenv(self._ENV, raising=False)
        with io.BytesIO() as buf:
            Image.new("RGB", (8, 8), (0, 128, 255)).save(buf, format="PNG")
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        image = await self._load(f"data:image/png;base64,{encoded}")
        assert image.size == (8, 8)
        # The image is identified by the digest of the bytes it was decoded from.
        tracker = MultimodalDataTracker(model_type="dummy")
        part = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}
        loaded = await parse_chat_message_content_part(part, tracker)["data"]
        assert loaded.raw_bytes_hash == blake3(base64.b64decode(encoded)).hexdigest()

    @pytest.mark.asyncio
    async def test_remote_url_not_checked_as_local(self, monkeypatch):
        monkeypatch.delenv(self._ENV, raising=False)
        with patch(
            "tensorrt_llm.inputs.media_io.ImageMediaIO.async_load",
            new_callable=AsyncMock,
            return_value="loaded",
        ) as load:
            assert await self._load("https://example.com/img.png") == "loaded"
        load.assert_awaited_once_with("https://example.com/img.png")

    @pytest.mark.asyncio
    async def test_oversized_local_file_refused(self, monkeypatch, media_dirs):
        allowed, _ = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        path = allowed / "img.png"
        monkeypatch.setattr(
            "tensorrt_llm.inputs.media_io._MAX_RESPONSE_BYTES", path.stat().st_size - 1
        )
        with pytest.raises(ValueError, match="maximum allowed size"):
            await self._load(f"file://{path}")

    @pytest.mark.asyncio
    async def test_audio_loaded_inside_allowed_directory(self, monkeypatch, media_dirs):
        import numpy as np
        import soundfile

        allowed, _ = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        path = allowed / "tone.wav"
        soundfile.write(path, np.zeros(160, dtype=np.float32), 16000)
        audio = await self._load(str(path), kind="audio_url")
        assert audio.sample_rate == 16000
        assert len(audio.samples) == 160
        assert audio.raw_bytes_hash == blake3(path.read_bytes()).hexdigest()
        plain = await self._load(str(path), kind="audio_url", processor=object())
        assert isinstance(plain, tuple) and plain[1] == 16000
        np.testing.assert_array_equal(plain[0], audio.samples)

    @pytest.mark.asyncio
    async def test_video_loaded_inside_allowed_directory(self, monkeypatch, media_dirs):
        import cv2
        import numpy as np
        from blake3 import blake3

        from tensorrt_llm.inputs.multimodal_data import VideoData

        allowed, _ = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        path = allowed / "clip.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # pyrefly: ignore [missing-attribute]
        writer = cv2.VideoWriter(str(path), fourcc, 30, (8, 8))
        assert writer.isOpened(), "OpenCV cannot open the mp4v video writer"
        for _ in range(2):
            writer.write(np.zeros((8, 8, 3), dtype=np.uint8))
        writer.release()
        video = await self._load(str(path), kind="video_url")
        # Processors and handoff builders get a VideoData keyed by its source bytes.
        assert isinstance(video, VideoData)
        assert video.raw_bytes_hash == blake3(path.read_bytes()).hexdigest()

    @pytest.mark.asyncio
    async def test_symlink_inside_allowed_directory_loaded(self, monkeypatch, media_dirs):
        allowed, _ = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        (allowed / "alias.png").symlink_to(allowed / "img.png")
        image = await self._load(f"file://{allowed}/alias.png")
        assert image.size == (8, 8)

    @pytest.mark.asyncio
    async def test_symlink_appearing_after_resolution_refused(self, monkeypatch, media_dirs):
        """An entry resolved as a regular file but found to be a symlink when opened is refused."""
        allowed, _ = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        link = allowed / "link.png"  # points outside the allowed directory
        real_realpath = os.path.realpath

        def realpath_before_swap(path, *args, **kwargs):
            if str(path) == str(link):
                return str(link)
            return real_realpath(path, *args, **kwargs)

        monkeypatch.setattr(os.path, "realpath", realpath_before_swap)
        with pytest.raises(ValueError, match="Local media paths are not accepted"):
            await self._load(f"file://{link}")

    @pytest.mark.asyncio
    @pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="the check reads /proc/self/fd")
    async def test_directory_swapped_for_symlink_after_resolution_refused(
        self, monkeypatch, media_dirs
    ):
        """A directory swapped for a symlink after resolution does not open a file elsewhere."""
        import posixpath

        from PIL import Image

        allowed, other = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        sub = allowed / "sub"
        sub.mkdir()
        Image.new("RGB", (8, 8), (0, 128, 255)).save(sub / "img.png")
        target = os.path.realpath(sub / "img.png")
        real_realpath = os.path.realpath

        def realpath_then_swap(path, *args, **kwargs):
            resolved = real_realpath(path, *args, **kwargs)
            if resolved == target and not sub.is_symlink():
                os.rename(sub, allowed / "sub.moved")
                os.symlink(other, sub)
            return resolved

        monkeypatch.setattr(posixpath, "realpath", realpath_then_swap)
        with pytest.raises(ValueError, match="Local media paths are not accepted"):
            await self._load(f"file://{sub}/img.png")

    @pytest.mark.asyncio
    @pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="the check reads /proc/self/fd")
    async def test_a_non_regular_file_outside_the_root_gets_the_location_refusal(
        self, monkeypatch, media_dirs
    ):
        """A file reached through a swapped directory is refused for its location.

        The refusal is the same whatever the file is.
        """
        import posixpath

        allowed, other = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        sub = allowed / "sub"
        sub.mkdir()
        (sub / "pipe.png").write_bytes(b"")
        os.mkfifo(other / "pipe.png")
        target = os.path.realpath(sub / "pipe.png")
        real_realpath = os.path.realpath

        def realpath_then_swap(path, *args, **kwargs):
            resolved = real_realpath(path, *args, **kwargs)
            if resolved == target and not sub.is_symlink():
                os.rename(sub, allowed / "sub.moved")
                os.symlink(other, sub)
            return resolved

        monkeypatch.setattr(posixpath, "realpath", realpath_then_swap)
        with pytest.raises(ValueError, match="Local media paths are not accepted"):
            await self._load(f"file://{sub}/pipe.png")

    @pytest.mark.asyncio
    async def test_fifo_refused_without_blocking(self, monkeypatch, media_dirs):
        allowed, _ = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        fifo = allowed / "pipe.png"
        os.mkfifo(fifo)
        with pytest.raises(ValueError, match="not a regular file"):
            await self._load(f"file://{fifo}")

    @pytest.mark.asyncio
    async def test_decoder_reads_the_opened_file_not_the_path(self, monkeypatch, media_dirs):
        """Once opened and checked, the file is decoded even if its path names another file."""
        from PIL import Image

        from tensorrt_llm.inputs import media_io

        allowed, _ = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        path = allowed / "img.png"  # 8x8 from the fixture
        real_open = media_io.open_allowed_local_media

        def open_then_replace(url):
            fd = real_open(url)
            replacement = allowed / "replacement.png"
            Image.new("RGB", (4, 4), (255, 0, 0)).save(replacement)
            os.replace(replacement, path)
            return fd

        monkeypatch.setattr(media_io, "open_allowed_local_media", open_then_replace)
        image = await self._load(f"file://{path}")
        assert image.size == (8, 8)

    @pytest.mark.asyncio
    async def test_file_that_grows_after_the_size_check_is_refused(self, monkeypatch, media_dirs):
        """The size limit holds for the bytes read, not only for the size seen at open."""
        from tensorrt_llm.inputs import media_io

        allowed, _ = media_dirs
        monkeypatch.setenv(self._ENV, str(allowed))
        path = allowed / "img.png"
        monkeypatch.setattr(media_io, "_MAX_RESPONSE_BYTES", path.stat().st_size)
        real_open = media_io.open_allowed_local_media

        def open_then_grow(url):
            fd = real_open(url)
            with open(path, "ab") as grown:
                grown.write(b"\0")
            return fd

        monkeypatch.setattr(media_io, "open_allowed_local_media", open_then_grow)
        with (
            monkeypatch.context() as patched,
            pytest.raises(ValueError, match="exceeds maximum allowed size"),
        ):
            # The size seen on the open file is checked before any byte is read.
            patched.setattr(os, "read", lambda *_: pytest.fail("read an oversized file"))
            await self._load(f"file://{path}")

    @pytest.mark.asyncio
    async def test_misconfigured_directory_refused_generically(
        self, monkeypatch, tmp_path, media_dirs
    ):
        missing = tmp_path / "missing"
        monkeypatch.setenv(self._ENV, str(missing))
        with pytest.raises(ValueError, match="Local media paths are not accepted") as excinfo:
            await self._load(str(media_dirs[0] / "img.png"))
        assert str(missing) not in str(excinfo.value)


def _b64_tensor(tensor: torch.Tensor) -> str:
    import base64
    import io

    import torch

    buffer = io.BytesIO()
    torch.save(tensor, buffer)
    return base64.b64encode(buffer.getvalue()).decode()


def _limited_tracker(embeds_max_bytes: int) -> MultimodalDataTracker:
    """Return a tracker whose server limits embeddings to ``embeds_max_bytes``."""
    return MultimodalDataTracker(
        model_type="dummy",
        multimodal_server_config=MultimodalServerConfig(embeds_max_bytes=embeds_max_bytes),
    )


class TestEmbedsParts:
    """image_embeds / video_embeds parts: metadata, validation and byte limits."""

    @pytest.fixture
    def mm_tracker(self):
        return MultimodalDataTracker(model_type="dummy")

    @pytest.mark.asyncio
    async def test_video_embeds_carry_grid_and_timing(self, mm_tracker):
        import torch

        embedding = torch.randn(8, 4, dtype=torch.bfloat16)
        part = {
            "type": "video_embeds",
            "video_embeds": {
                "data": _b64_tensor(embedding),
                "video_grid_thw": [2, 4, 4],
                "fps": 2.0,
                "frames_indices": [0, 1, 2, 3],
            },
        }
        result = parse_chat_message_content_part(part, mm_tracker)
        assert result["modality"] == "video" and result["is_embedding"]
        item = await result["data"]
        assert torch.equal(item.pop("mm_embeddings"), embedding)
        assert item == {"video_grid_thw": [2, 4, 4], "fps": 2.0, "frames_indices": [0, 1, 2, 3]}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("part_type", "metadata", "key"),
        [
            ("image_embeds", {}, "image_grid_thw"),
            ("video_embeds", {"video_grid_thw": [2, 4, 4]}, "fps"),
        ],
    )
    async def test_null_metadata_is_absent(self, mm_tracker, part_type, metadata, key):
        import torch

        data = _b64_tensor(torch.randn(8, 4))
        items = []
        for content in ({**metadata}, {**metadata, key: None}):
            part = {"type": part_type, part_type: {"data": data, **content}}
            items.append(await parse_chat_message_content_part(part, mm_tracker)["data"])
        missing, null = items
        # The model rejects None values, so a null key must reach it as absent.
        if isinstance(missing, dict):
            assert torch.equal(null.pop("mm_embeddings"), missing.pop("mm_embeddings"))
            assert null == missing
        else:
            assert torch.equal(null, missing)

    @pytest.mark.parametrize(
        ("part", "match"),
        [
            (
                {"type": "video_embeds", "video_embeds": {"data": "AA==", "pixel_values": 1}},
                "Unsupported",
            ),
            ({"type": "image_embeds", "image_embeds": {"data": "AA==", "fps": 1.0}}, "Unsupported"),
            ({"type": "video_embeds", "video_embeds": {"data": 3}}, "base64 'data'"),
            ({"type": "video_embeds", "video_embeds": "AA=="}, "must be an object"),
            ({"type": "video_embeds"}, "must be an object"),
            ({"type": "image_embeds", "image_embeds": None}, "must be an object"),
        ],
    )
    def test_malformed_parts_are_rejected_before_decode(self, mm_tracker, part, match):
        with pytest.raises(ValueError, match=match):
            parse_chat_message_content_part(part, mm_tracker)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("part_type", ["image_embeds", "video_embeds"])
    @pytest.mark.parametrize(
        ("dtype", "value"),
        # 1032 is the next bfloat16 value above 1024.
        [(torch.float32, v) for v in (float("nan"), float("inf"), 3.4e38, 1025.0, -1025.0)]
        + [(torch.bfloat16, 1032.0), (torch.bfloat16, -1032.0)],
    )
    async def test_non_finite_or_out_of_range_values_are_rejected(
        self, mm_tracker, part_type, dtype, value
    ):
        embedding = torch.zeros(4, 8, dtype=dtype)
        embedding[1, 2] = value
        part = {"type": part_type, part_type: {"data": _b64_tensor(embedding)}}
        load = parse_chat_message_content_part(part, mm_tracker)["data"]
        with pytest.raises(ValueError, match="NaN, Inf or values outside"):
            await load

    @pytest.mark.asyncio
    @pytest.mark.parametrize("part_type", ["image_embeds", "video_embeds"])
    @pytest.mark.parametrize("sign", [1.0, -1.0])
    @pytest.mark.parametrize(
        ("dtype", "value"),
        [(dtype, 1024.0) for dtype in (torch.float32, torch.float16, torch.bfloat16)],
    )
    async def test_values_at_the_bound_load(self, mm_tracker, part_type, sign, dtype, value):
        embedding = torch.zeros(4, 8, dtype=dtype)
        embedding[1, 2] = sign * value
        part = {"type": part_type, part_type: {"data": _b64_tensor(embedding)}}
        loaded = await parse_chat_message_content_part(part, mm_tracker)["data"]
        assert torch.equal(loaded, embedding)

    @pytest.mark.asyncio
    async def test_integer_embeddings_are_rejected(self, mm_tracker):
        import torch

        result = parse_chat_message_content_part(
            {
                "type": "image_embeds",
                "image_embeds": {"data": _b64_tensor(torch.ones(2, 2, dtype=torch.int32))},
            },
            mm_tracker,
        )
        with pytest.raises(ValueError, match="unsupported dtype"):
            await result["data"]

    @pytest.mark.asyncio
    async def test_payload_that_is_not_a_tensor_is_rejected(self, mm_tracker):
        import torch

        result = parse_chat_message_content_part(
            {"type": "image_embeds", "image_embeds": {"data": _b64_tensor({"x": torch.ones(1)})}},
            mm_tracker,
        )
        with pytest.raises(ValueError, match="unsupported pickle opcode"):
            await result["data"]

    def test_request_byte_limit_spans_parts(self):
        import torch

        data = _b64_tensor(torch.zeros(16, 16))
        min_part = _chat_utils._MM_EMBEDS_MIN_PART_BYTES
        mm_tracker = _limited_tracker(min_part * 3 // 2)
        part = {"type": "image_embeds", "image_embeds": {"data": data}}
        first = parse_chat_message_content_part(part, mm_tracker)
        first["data"].close()
        with pytest.raises(
            ValueError, match=f"exceed the .* set by {_chat_utils.MM_EMBEDS_MAX_BYTES_ENV}"
        ):
            parse_chat_message_content_part(part, mm_tracker)

    def test_each_part_is_charged_at_least_the_minimum(self):
        import torch

        min_part = _chat_utils._MM_EMBEDS_MIN_PART_BYTES
        mm_tracker = _limited_tracker(100 * min_part)
        # Parts just under the minimum, whose line-break allowance must not
        # bring their charge below it.
        data = _b64_tensor(torch.zeros(16, 980))
        assert len(data) < min_part * 4 // 3 < len(data) + len(data) // 38
        part = {"type": "image_embeds", "image_embeds": {"data": data}}
        for _ in range(100):
            parse_chat_message_content_part(part, mm_tracker)["data"].close()
        with pytest.raises(ValueError, match=f"exceed the .*at least {min_part} bytes"):
            parse_chat_message_content_part(part, mm_tracker)

    def test_part_above_the_minimum_is_charged_its_length(self):
        import torch

        min_part = _chat_utils._MM_EMBEDS_MIN_PART_BYTES
        mm_tracker = _limited_tracker(3 * min_part)
        data = _b64_tensor(torch.zeros(128, 256))
        assert len(data) > 2 * min_part * 4 // 3
        part = {"type": "image_embeds", "image_embeds": {"data": data}}
        parse_chat_message_content_part(part, mm_tracker)["data"].close()
        with pytest.raises(ValueError, match="exceed the"):
            parse_chat_message_content_part(part, mm_tracker)

    @pytest.mark.asyncio
    async def test_line_breaks_are_not_charged(self) -> None:
        import torch

        embedding = torch.zeros(128, 256)
        raw = base64.b64decode(_b64_tensor(embedding))
        wrapped = base64.encodebytes(raw).decode("ascii").replace("\n", "\r\n")
        assert len(wrapped) > 4 * ((len(raw) + 2) // 3)
        mm_tracker = _limited_tracker(len(raw))
        part = {"type": "image_embeds", "image_embeds": {"data": wrapped}}
        loaded = await parse_chat_message_content_part(part, mm_tracker)["data"]
        assert torch.equal(loaded, embedding)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["archives", "minimum", "view"])
    async def test_decoded_bytes_are_charged(self, kind: str) -> None:
        import torch

        small = kind == "minimum"
        tensor = torch.zeros(1, 1) if small else torch.zeros(128, 256)
        data = _b64_tensor(tensor[:1] if kind == "view" else tensor)
        archive = len(base64.b64decode(data))
        # Two parts pass the base64 check, whose allowance for line breaks
        # lets unwrapped text decode past the limit, but not the decoded one,
        # which charges whole archives, not only their storage, and a view
        # its whole storage. Small parts pass the base64 check's rounded
        # minimum, but each decoded one counts as the whole minimum.
        budget = 2 * (_chat_utils._MM_EMBEDS_MIN_PART_BYTES if small else archive)
        part = {"type": "image_embeds", "image_embeds": {"data": data}}
        mm_tracker = _limited_tracker(budget - 1)
        loads = [parse_chat_message_content_part(part, mm_tracker)["data"] for _ in range(2)]
        with pytest.raises(ValueError, match="exceed the"):
            await asyncio.gather(*loads)
        # Both fit a budget of exactly their charge.
        mm_tracker = _limited_tracker(budget)
        loads = [parse_chat_message_content_part(part, mm_tracker)["data"] for _ in range(2)]
        expected = tensor[:1] if kind == "view" else tensor
        for loaded in await asyncio.gather(*loads):
            assert torch.equal(loaded, expected)

    @pytest.mark.asyncio
    async def test_at_most_eight_parts_of_a_request_decode_at_once(self, mm_tracker, monkeypatch):
        import torch

        in_flight = 0
        peak = 0

        async def counting_decoder(data, **kwargs):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0)
            in_flight -= 1
            return load_base64_tensor_sized(data, **kwargs)

        monkeypatch.setattr(_chat_utils, "async_load_base64_tensor_sized", counting_decoder)
        tensors = [torch.full((1, 1), float(i)) for i in range(20)]
        payloads = [_b64_tensor(t) for t in tensors]
        loads = [
            parse_chat_message_content_part(
                {"type": "image_embeds", "image_embeds": {"data": data}}, mm_tracker
            )["data"]
            for data in payloads
        ]
        loaded = await asyncio.wait_for(asyncio.gather(*loads), timeout=10)
        assert all(torch.equal(a, b) for a, b in zip(loaded, tensors, strict=True))
        assert peak == 8

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resolve_media", [True, False])
    async def test_byte_limit_applies_only_to_decoded_media(self, monkeypatch, resolve_media):
        import gc
        import warnings

        import torch

        data = _b64_tensor(torch.zeros(16, 16))
        server_config = MultimodalServerConfig(
            embeds_max_bytes=_chat_utils._MM_EMBEDS_MIN_PART_BYTES
        )
        decoder = AsyncMock()
        monkeypatch.setattr(_chat_utils, "async_load_base64_tensor_sized", decoder)
        part = {"type": "image_embeds", "image_embeds": {"data": data}}
        messages = [{"role": "user", "content": [part, part]}]

        def parse():
            return parse_chat_messages_coroutines(
                messages,
                MagicMock(),
                server_config,
                model_type_override="qwen2_vl",
                resolve_media=resolve_media,
            )

        if resolve_media:
            with pytest.raises(ValueError, match="exceed the"):
                parse()
            return
        # A generation-only worker discards the parts without decoding them.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert await parse()[1] == (None, None)
            gc.collect()
        decoder.assert_not_called()
        assert not [w for w in caught if "never awaited" in str(w.message)]
        # Neither charge applies to a tracker that does not resolve media.
        tracker = MultimodalDataTracker(
            model_type="dummy", multimodal_server_config=server_config, charge_embeddings=False
        )
        limit = server_config.embeds_max_bytes
        tracker.charge_embedding_payload(8 * limit, limit)
        tracker.charge_decoded_embedding(2 * limit, limit)

    @pytest.mark.parametrize(
        ("failure", "match"),
        [
            ("limit_same_message", "exceed the"),
            ("limit_next_message", "exceed the"),
            ("limit_after_text_message", "exceed the"),
            ("tool_call", "must be valid JSON"),
            ("registration", "does not accept video input"),
        ],
    )
    def test_failed_parse_closes_parked_decoders(self, monkeypatch, failure, match):
        import gc
        import inspect
        import warnings

        import torch

        data = _b64_tensor(torch.zeros(16, 16))
        parts = 3 if failure == "registration" else 1
        server_config = MultimodalServerConfig(
            embeds_max_bytes=parts * _chat_utils._MM_EMBEDS_MIN_PART_BYTES
        )
        decoder = AsyncMock()
        monkeypatch.setattr(_chat_utils, "async_load_base64_tensor_sized", decoder)
        loads = []
        parse_embeds_part = _chat_utils._parse_embeds_part

        def recording_parse(*args, **kwargs):
            loads.append(parse_embeds_part(*args, **kwargs))
            return loads[-1]

        monkeypatch.setattr(_chat_utils, "_parse_embeds_part", recording_parse)
        part = {"type": "image_embeds", "image_embeds": {"data": data}}
        model_type = "qwen2_vl"
        if failure == "limit_same_message":
            messages = [{"role": "user", "content": [part, part]}]
        elif failure == "limit_next_message":
            messages = [{"role": "user", "content": [part]}] * 2
        elif failure == "limit_after_text_message":
            # Only the tracker still holds the first message's load.
            text = {"role": "user", "content": "and then"}
            messages = [
                {"role": "user", "content": [part]},
                text,
                {"role": "user", "content": [part]},
            ]
        elif failure == "tool_call":
            tool_call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{"}}
            messages = [{"role": "assistant", "content": [part], "tool_calls": [tool_call]}]
        else:
            # The image registers; the image-only model then rejects the video.
            video = {"type": "video_embeds", "video_embeds": {"data": data}}
            messages = [{"role": "user", "content": [part, video, part]}]
            model_type = "llava_next"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises((ValueError, TypeError), match=match):
                parse_chat_messages_coroutines(
                    messages, MagicMock(), server_config, model_type_override=model_type
                )
            gc.collect()
        assert loads
        assert all(inspect.getcoroutinestate(load) == inspect.CORO_CLOSED for load in loads)
        decoder.assert_not_called()
        assert not [w for w in caught if "never awaited" in str(w.message)]

    @pytest.mark.asyncio
    async def test_mixed_embeds_keep_send_order(self, monkeypatch):
        import torch

        monkeypatch.setattr(
            _chat_utils,
            "async_load_base64_tensor_sized",
            AsyncMock(return_value=(torch.zeros(1), 4)),
        )
        data = _b64_tensor(torch.zeros(4, 8))

        def video():
            return {
                "type": "video_embeds",
                "video_embeds": {"data": data, "video_grid_thw": [1, 4, 4]},
            }

        image = {
            "type": "image_embeds",
            "image_embeds": {"data": data, "image_grid_thw": [1, 4, 4]},
        }
        messages = [
            {
                "role": "user",
                "content": [video(), image, video(), {"type": "text", "text": "In order?"}],
            }
        ]
        conversation, mm_coroutines, _, _ = parse_chat_messages_coroutines(
            messages, MagicMock(), None, model_type_override=_MM_MODEL_TYPE
        )
        await mm_coroutines
        content = conversation[0]["content"]
        found = sorted(
            (match.start(), placeholder)
            for placeholder in (_IMG_PLACEHOLDER, _VIDEO_PLACEHOLDER)
            for match in re.finditer(re.escape(placeholder), content)
        )
        assert [placeholder for _, placeholder in found] == [
            _VIDEO_PLACEHOLDER,
            _IMG_PLACEHOLDER,
            _VIDEO_PLACEHOLDER,
        ]

    @pytest.mark.asyncio
    async def test_each_message_keeps_its_own_placeholders(self, monkeypatch):
        import torch

        # This model's template ranks image before video across the request.
        model_type = "NemotronH_Nano_VL_V2"
        monkeypatch.setattr(
            _chat_utils,
            "async_load_base64_tensor_sized",
            AsyncMock(return_value=(torch.zeros(1), 4)),
        )
        data = _b64_tensor(torch.zeros(4, 8))
        messages = [
            {
                "role": "user",
                "content": [{"type": "video_embeds", "video_embeds": {"data": data}}],
            },
            {
                "role": "user",
                "content": [{"type": "image_embeds", "image_embeds": {"data": data}}],
            },
        ]
        conversation, mm_coroutines, _, _ = parse_chat_messages_coroutines(
            messages, MagicMock(), None, model_type_override=model_type
        )
        await mm_coroutines
        # The parse registered the model.
        assert MULTIMODAL_PLACEHOLDER_REGISTRY.get_prompt_modality_order(model_type) == (
            "image",
            "video",
            "audio",
        )
        placeholders = {
            modality: MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholder(model_type, modality)
            for modality in ("image", "video")
        }
        pattern = "|".join(re.escape(p) for p in placeholders.values())
        for message, modality in zip(conversation, ("video", "image")):
            assert re.findall(pattern, message["content"]) == [placeholders[modality]]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("slow_is_embedding", [False, True])
    async def test_failed_load_cancels_loads_still_running(self, slow_is_embedding):
        import asyncio

        started, cancelled = asyncio.Event(), asyncio.Event()

        async def slow_load():
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        async def failing_load():
            await started.wait()
            raise ValueError("bad payload")

        tracker = MultimodalDataTracker(model_type="qwen2_vl")
        tracker.add_data("image", slow_load(), is_embedding=slow_is_embedding)
        tracker.add_data("image", failing_load(), is_embedding=True)
        with pytest.raises(ValueError, match="bad payload"):
            await asyncio.wait_for(tracker.retrieve_all_async(), timeout=30)
        assert cancelled.is_set()
        assert asyncio.all_tasks() == {asyncio.current_task()}

    @pytest.mark.asyncio
    async def test_failed_render_cancels_loads_still_running(self, monkeypatch):
        import asyncio

        from tensorrt_llm.serve.render import chat as render_chat

        started, cancelled = asyncio.Event(), asyncio.Event()

        async def slow_load():
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        async def failing_render(*args, **kwargs):
            await started.wait()
            raise ValueError("bad template")

        monkeypatch.setattr(render_chat, "render_conversation", failing_render)
        monkeypatch.setattr(render_chat, "renders_from_loaded_media", lambda model_type: False)
        with pytest.raises(ValueError, match="bad template"):
            await asyncio.wait_for(
                render_chat.render_conversation_with_media(MagicMock(), slow_load()), timeout=30
            )
        assert cancelled.is_set()
        assert asyncio.all_tasks() == {asyncio.current_task()}
