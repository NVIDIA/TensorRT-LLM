# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Tests for content-format-driven chat template dispatch and placeholder handling."""

import threading
from unittest.mock import Mock

import pytest
from transformers import PreTrainedTokenizerBase

from tensorrt_llm.inputs.content_format import ContentFormat
from tensorrt_llm.inputs.registry import (
    MULTIMODAL_PLACEHOLDER_REGISTRY,
    MultimodalPlaceholderMetadata,
    MultimodalPlaceholderPlacement,
)
from tensorrt_llm.inputs.utils import (
    ConversationMessage,
    MultimodalDataTracker,
    _build_openai_content,
    _resolve_content_format,
    add_multimodal_placeholders,
    apply_chat_template,
    apply_mm_placeholders,
    async_apply_chat_template,
    interleave_mm_placeholders,
)
from tensorrt_llm.tokenizer import TransformersTokenizer

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True, scope="module")
def _register_test_models():
    """Register temporary test models for each test, then clean up."""
    # STRING format model (explicit)
    MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
        "test_string_model",
        MultimodalPlaceholderMetadata(
            placeholder_map={"image": "<image>", "video": "<video>"},
            placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
            placeholders_separator="\n",
            content_format=ContentFormat.STRING,
        ),
    )
    # OPENAI format model (explicit)
    MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
        "test_openai_model",
        MultimodalPlaceholderMetadata(
            placeholder_map={"image": "<image>"},
            placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
            placeholders_separator="\n",
            content_format=ContentFormat.OPENAI,
        ),
    )
    # Auto-detect model (content_format=None)
    MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
        "test_auto_model",
        MultimodalPlaceholderMetadata(
            placeholder_map={"image": "<img>"},
            placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
            placeholders_separator="\n",
        ),
    )
    # PASSTHROUGH format model (skip chat template entirely)
    MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
        "test_passthrough_model",
        MultimodalPlaceholderMetadata(
            placeholder_map={"image": "<image>"},
            placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
            content_format=ContentFormat.PASSTHROUGH,
        ),
    )

    yield

    for mt in (
        "test_string_model",
        "test_openai_model",
        "test_auto_model",
        "test_passthrough_model",
    ):
        try:
            MULTIMODAL_PLACEHOLDER_REGISTRY.remove_placeholder_metadata(mt)
        except ValueError:
            pass


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
class TestQwen35PlaceholderOrder:
    def test_frame_labels_stay_with_their_images(self, model_type: str) -> None:
        image = "<|vision_start|><|image_pad|><|vision_end|>"
        content_parts = []
        for index in range(4):
            content_parts.extend([f"Frame {index + 1}: ", {"type": "image", "media_index": index}])
        message = ConversationMessage(
            role="user",
            content="Frame 1: Frame 2: Frame 3: Frame 4: ",
            media=[],
            content_parts=content_parts,
        )
        tracker = Mock(spec=MultimodalDataTracker)
        tracker.placeholder_modalities.return_value = {image: "image"}
        tracker.item_order.return_value = []

        apply_mm_placeholders(model_type, message, {image: 4}, tracker)

        assert message["content"] == (
            f"Frame 1: {image}Frame 2: {image}Frame 3: {image}Frame 4: {image}"
        )

    def test_mixed_media_preserve_content_order(self, model_type: str) -> None:
        image = "<|vision_start|><|image_pad|><|vision_end|>"
        video = "<|vision_start|><|video_pad|><|vision_end|>"
        message = ConversationMessage(
            role="user",
            content="Video: Image: Compare.",
            media=[],
            content_parts=[
                "Video: ",
                {"type": "video", "media_index": 0},
                "Image: ",
                {"type": "image", "media_index": 1},
                "Compare.",
            ],
        )
        tracker = Mock(spec=MultimodalDataTracker)
        tracker.placeholder_modalities.return_value = {image: "image", video: "video"}
        tracker.item_order.return_value = []

        apply_mm_placeholders(model_type, message, {image: 1, video: 1}, tracker)

        assert message["content"] == f"Video: {video}Image: {image}Compare."

    def test_without_content_parts_keeps_bulk_placement(self, model_type: str) -> None:
        image = "<|vision_start|><|image_pad|><|vision_end|>"
        message = ConversationMessage(role="user", content="Compare.", media=[])
        tracker = Mock(spec=MultimodalDataTracker)
        tracker.item_order.return_value = []

        apply_mm_placeholders(model_type, message, {image: 2}, tracker)

        assert message["content"] == f"{image}{image}Compare."


class TestResolveContentFormat:
    def test_explicit_string(self):
        fmt = _resolve_content_format("test_string_model", None)
        assert fmt == ContentFormat.STRING

    def test_explicit_openai(self):
        fmt = _resolve_content_format("test_openai_model", None)
        assert fmt == ContentFormat.OPENAI

    def test_auto_detect_openai_template(self):
        template = (
            "{% for m in messages %}"
            "{% for c in m['content'] %}"
            "{% if c['type'] == 'text' %}{{ c['text'] }}{% endif %}"
            "{% endfor %}{% endfor %}"
        )
        fmt = _resolve_content_format("test_auto_model", template)
        assert fmt == ContentFormat.OPENAI

    def test_auto_detect_string_template(self):
        template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
        fmt = _resolve_content_format("test_auto_model", template)
        assert fmt == ContentFormat.STRING

    def test_explicit_passthrough(self):
        fmt = _resolve_content_format("test_passthrough_model", None)
        assert fmt == ContentFormat.PASSTHROUGH

    def test_unknown_model_defaults_to_string(self):
        fmt = _resolve_content_format("unknown_model", None)
        assert fmt == ContentFormat.STRING


class TestBuildOpenAIContent:
    def test_with_content_parts(self):
        conv = ConversationMessage(
            role="user",
            content="Hello",
            media=[],
            content_parts=[
                "Hello",
                {"type": "image", "media_index": 0},
                " world",
            ],
        )
        result = _build_openai_content(conv, {"<image>": 1})
        assert result == [
            {"type": "text", "text": "Hello"},
            {"type": "image"},
            {"type": "text", "text": " world"},
        ]

    def test_without_content_parts_fallback(self):
        conv = ConversationMessage(
            role="user",
            content="Hello",
            media=[],
        )
        result = _build_openai_content(conv, {"<image>": 2})
        assert result == [
            {"type": "text", "text": "Hello"},
            {"type": "image"},
            {"type": "image"},
        ]

    def test_video_modality_inference(self):
        conv = ConversationMessage(role="user", content="Describe", media=[])
        result = _build_openai_content(conv, {"<video>": 1})
        assert result == [
            {"type": "text", "text": "Describe"},
            {"type": "video"},
        ]


class TestInterleaveMmPlaceholders:
    def test_basic_interleaving(self):
        content_parts = [
            "Hello",
            {"type": "image", "media_index": 0},
            " what is this?",
        ]
        result = interleave_mm_placeholders(
            "test_string_model", content_parts, {"<image>": 1}, {"<image>": "image"}
        )
        assert result == "Hello\n<image>\n what is this?"

    def test_multiple_images(self):
        content_parts = [
            {"type": "image", "media_index": 0},
            "Compare these:",
            {"type": "image", "media_index": 1},
        ]
        result = interleave_mm_placeholders(
            "test_string_model", content_parts, {"<image>": 2}, {"<image>": "image"}
        )
        assert result == "<image>\nCompare these:\n<image>"

    def test_empty_content_parts_fallback(self):
        result = interleave_mm_placeholders(
            "test_string_model", [], {"<image>": 1}, {"<image>": "image"}
        )
        # Falls back to add_multimodal_placeholders
        assert "<image>" in result

    def test_mixed_modalities(self):
        content_parts = [
            {"type": "image", "media_index": 0},
            "Describe the image and video",
            {"type": "video", "media_index": 1},
        ]
        result = interleave_mm_placeholders(
            "test_string_model",
            content_parts,
            {"<image>": 1, "<video>": 1},
            {"<image>": "image", "<video>": "video"},
        )
        assert result == "<image>\nDescribe the image and video\n<video>"

    def test_numbered_placeholders(self):
        """Some multimodal models use unique per-item placeholders."""
        content_parts = [
            {"type": "image", "media_index": 0},
            "Compare these two images:",
            {"type": "image", "media_index": 1},
        ]
        result = interleave_mm_placeholders(
            "test_string_model",
            content_parts,
            {"<|image_1|>": 1, "<|image_2|>": 1},
            {"<|image_1|>": "image", "<|image_2|>": "image"},
        )
        assert result == "<|image_1|>\nCompare these two images:\n<|image_2|>"

    def test_numbered_placeholders_three_images(self):
        """Three unique image placeholders interleaved with text."""
        content_parts = [
            "First:",
            {"type": "image", "media_index": 0},
            "Second:",
            {"type": "image", "media_index": 1},
            "Third:",
            {"type": "image", "media_index": 2},
        ]
        result = interleave_mm_placeholders(
            "test_string_model",
            content_parts,
            {"<|image_1|>": 1, "<|image_2|>": 1, "<|image_3|>": 1},
            {"<|image_1|>": "image", "<|image_2|>": "image", "<|image_3|>": "image"},
        )
        assert result == "First:\n<|image_1|>\nSecond:\n<|image_2|>\nThird:\n<|image_3|>"

    def test_shared_placeholder_with_count(self):
        """Shared placeholder repeated by count (non-numbered models)."""
        content_parts = [
            {"type": "image", "media_index": 0},
            "text",
            {"type": "image", "media_index": 1},
        ]
        result = interleave_mm_placeholders(
            "test_string_model",
            content_parts,
            {"<image>": 2},
            {"<image>": "image"},
        )
        assert result == "<image>\ntext\n<image>"

    def test_ambiguous_placeholder_resolved_by_mapping(self):
        """Explicit mapping resolves placeholders that have no modality hint."""
        content_parts = [
            {"type": "video", "media_index": 0},
            "text",
        ]
        result = interleave_mm_placeholders(
            "test_string_model",
            content_parts,
            {"<media_token>": 1},
            {"<media_token>": "video"},
        )
        assert result == "<media_token>\ntext"

    def test_missing_placeholder_in_mapping_raises(self):
        """KeyError when a placeholder is not in the mapping."""
        content_parts = [
            {"type": "image", "media_index": 0},
        ]
        with pytest.raises(KeyError, match="not found in placeholder_modalities"):
            interleave_mm_placeholders(
                "test_string_model",
                content_parts,
                {"<image>": 1},
                {},
            )


class TestAddMultimodalPlaceholdersDedup:
    """Tests for placeholder deduplication in add_multimodal_placeholders.

    When a client (e.g. VLMEvalKit) already embeds <image> in the prompt text
    AND sends image data via image_url, TRT-LLM must not insert a duplicate.
    """

    def test_no_duplicate_when_placeholder_already_in_text(self):
        result = add_multimodal_placeholders(
            "test_string_model",
            "<image>\nWhat is shown?",
            {"<image>": 1},
        )
        assert result.count("<image>") == 1
        assert result == "<image>\nWhat is shown?"

    def test_adds_placeholder_when_not_in_text(self):
        result = add_multimodal_placeholders(
            "test_string_model",
            "What is shown?",
            {"<image>": 1},
        )
        assert result.count("<image>") == 1
        assert result == "<image>\nWhat is shown?"

    def test_partial_dedup_multiple_images(self):
        """Text has 1 placeholder but 3 images — should add 2 more."""
        result = add_multimodal_placeholders(
            "test_string_model",
            "<image>\nCompare these images",
            {"<image>": 3},
        )
        assert result.count("<image>") == 3

    def test_no_extra_when_all_present(self):
        """Text already has all placeholders — nothing to add."""
        text = "<image>\n<image>\nCompare"
        result = add_multimodal_placeholders(
            "test_string_model",
            text,
            {"<image>": 2},
        )
        assert result == text
        assert result.count("<image>") == 2

    def test_excess_existing_placeholders_preserved(self):
        """Text has more placeholders than expected — don't remove any."""
        text = "<image>\n<image>\n<image>\nDescribe"
        result = add_multimodal_placeholders(
            "test_string_model",
            text,
            {"<image>": 2},
        )
        assert result == text
        assert result.count("<image>") == 3


class TestAsyncApplyChatTemplate:
    @pytest.mark.asyncio
    async def test_runs_in_worker_thread(self):
        event_loop_thread_id = threading.current_thread().ident

        class TrackingTokenizer:
            def __init__(self):
                self.worker_thread_id = None

            def apply_chat_template(self, **_):
                self.worker_thread_id = threading.current_thread().ident
                return "rendered"

        tokenizer = TrackingTokenizer()

        result = await async_apply_chat_template(
            model_type="test_string_model",
            tokenizer=tokenizer,
            processor=None,
            conversation=[ConversationMessage(role="user", content="hello", media=[])],
            add_generation_prompt=True,
            mm_placeholder_counts=[{}],
            chat_template="{{ messages }}",
        )

        assert result == "rendered"
        assert tokenizer.worker_thread_id is not None
        assert tokenizer.worker_thread_id != event_loop_thread_id


class TestPythonChatTemplate:
    @pytest.mark.parametrize("model_type", ["kimi_k25", "kimi_linear"])
    @pytest.mark.parametrize("template_source", ["tokenizer", "request"])
    def test_jinja_override_preserves_tool_preprocessing(
        self, template_source: str, model_type: str
    ) -> None:
        class ToolPreprocessingTokenizer(PreTrainedTokenizerBase):
            def apply_chat_template(self, conversation, tools=None, **kwargs):
                # Kimi-K2.5/K2.6 preprocess tools before delegating to the Jinja renderer.
                kwargs["tools_ts_str"] = f"declare function {tools[0]['function']['name']}();"
                return super().apply_chat_template(conversation, tools=tools, **kwargs)

        template = "SELECTED:{{ tools_ts_str }}|{{ messages[0].content }}"
        tokenizer = ToolPreprocessingTokenizer(
            chat_template=template if template_source == "tokenizer" else "DEFAULT"
        )
        result = apply_chat_template(
            model_type=model_type,
            tokenizer=TransformersTokenizer(tokenizer),
            processor=None,
            conversation=[ConversationMessage(role="user", content="hello", media=[])],
            add_generation_prompt=True,
            mm_placeholder_counts=[{}],
            tools=[{"type": "function", "function": {"name": "echo"}}],
            chat_template=template if template_source == "request" else None,
        )

        assert result == "SELECTED:declare function echo();|hello"

    @pytest.mark.parametrize(
        ("enable_tokenize", "expected"),
        [(False, "native-rendered"), (True, [1, 2, 3])],
    )
    def test_uses_native_renderer_without_jinja_template(self, enable_tokenize, expected):
        import copy

        class NativeTokenizer:
            chat_template = None

            def __init__(self):
                self.captured = None

            def get_chat_template(self, *_args, **_kwargs):
                raise AssertionError("Jinja resolution should be bypassed")

            def apply_chat_template(self, conversation, **kwargs):
                self.captured = (copy.deepcopy(conversation), kwargs)
                return [1, 2, 3] if kwargs["tokenize"] else "native-rendered"

        class Processor:
            chat_template = None

        conversation = [
            ConversationMessage(role="user", content="hello", media=[], content_parts=["hello"])
        ]
        tools = [{"type": "function", "function": {"name": "echo"}}]
        inner_tokenizer = NativeTokenizer()

        result = apply_chat_template(
            model_type="kimi_linear",
            tokenizer=TransformersTokenizer(inner_tokenizer),
            processor=Processor(),
            conversation=conversation,
            add_generation_prompt=True,
            mm_placeholder_counts=[{}],
            tools=tools,
            chat_template_kwargs={"thinking_effort": "high"},
            enable_tokenize=enable_tokenize,
        )

        assert result == expected
        captured_conversation, captured_kwargs = inner_tokenizer.captured
        assert captured_conversation == [{"role": "user", "content": "hello"}]
        assert captured_kwargs == {
            "tools": tools,
            "tokenize": enable_tokenize,
            "add_generation_prompt": True,
            "thinking_effort": "high",
        }

    def test_native_renderer_preserves_structured_content_and_image_pad_count(self):
        vision_start, image_pad, vision_end = 248053, 248056, 248054

        class Qwen4Tokenizer:
            chat_template = None

            def __init__(self):
                self.captured = None

            def apply_chat_template(
                self,
                conversation,
                tools=None,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=None,
                reasoning_effort=None,
                preserve_thinking=True,
            ):
                self.captured = conversation
                assert tokenize is True
                token_ids = []
                for msg in conversation:
                    for part in msg["content"]:
                        if part["type"] == "text":
                            token_ids.extend(ord(ch) for ch in part["text"])
                        elif part["type"] == "image":
                            token_ids.extend([vision_start, image_pad, vision_end])
                return token_ids

        # Registered as STRING (matching qwen4_exp / qwen4_moe) so explicit STRING Jinja
        # templates keep their contract while Qwen4Tokenizer still gets structured OpenAI parts.
        model_type = "test_native_qwen4_mm"
        ph = "<|vision_start|><|image_pad|><|vision_end|>"
        MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
            model_type,
            MultimodalPlaceholderMetadata(
                placeholder_map={"image": ph},
                placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
                placeholders_separator="",
                content_format=ContentFormat.STRING,
            ),
        )
        try:
            before, after = "Before <|image_pad|> ", " after"
            conversation = [
                ConversationMessage(
                    role="user",
                    content=before + after,
                    media=[{"modality": "image", "data": object(), "is_embedding": False}],
                    content_parts=[before, {"type": "image", "media_index": 0}, after],
                )
            ]
            tok = Qwen4Tokenizer()
            token_ids = apply_chat_template(
                model_type=model_type,
                tokenizer=TransformersTokenizer(tok),
                processor=type("P", (), {"chat_template": None})(),
                conversation=conversation,
                add_generation_prompt=True,
                mm_placeholder_counts=[{ph: 1}],
                enable_tokenize=True,
            )
            assert tok.captured == [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": before},
                        {"type": "image"},
                        {"type": "text", "text": after},
                    ],
                }
            ]
            assert token_ids.count(image_pad) == 1
            assert token_ids == [
                *(ord(ch) for ch in before),
                vision_start,
                image_pad,
                vision_end,
                *(ord(ch) for ch in after),
            ]

            # Without content_parts (e.g. default_multimodal_input_loader), a placeholder
            # already in content is replaced in place rather than appending a second image.
            loader_conv = [
                ConversationMessage(
                    role="user",
                    content=f"Before {ph} after",
                    media=[{"modality": "image", "data": object(), "is_embedding": False}],
                )
            ]
            apply_chat_template(
                model_type=model_type,
                tokenizer=TransformersTokenizer(tok),
                processor=type("P", (), {"chat_template": None})(),
                conversation=loader_conv,
                add_generation_prompt=True,
                mm_placeholder_counts=[{ph: 1}],
                enable_tokenize=True,
            )
            assert tok.captured == [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Before "},
                        {"type": "image"},
                        {"type": "text", "text": " after"},
                    ],
                }
            ]

            # Explicit STRING Jinja template still receives string content; OPENAI Jinja
            # template renders on shallow copies so caller conversation stays a string.
            jinja_seen = []

            class _JinjaTokenizer:
                chat_template = "{{ messages }}"

                def apply_chat_template(self, conversation, **kwargs):
                    jinja_seen.append(conversation)
                    return "rendered"

            jinja_conv = [
                ConversationMessage(
                    role="user",
                    content="describe",
                    media=[{"modality": "image", "data": object(), "is_embedding": False}],
                )
            ]
            apply_chat_template(
                model_type=model_type,
                tokenizer=TransformersTokenizer(_JinjaTokenizer()),
                processor=type("P", (), {"chat_template": None})(),
                conversation=jinja_conv,
                add_generation_prompt=False,
                mm_placeholder_counts=[{ph: 1}],
                chat_template="{{ messages }}",
                enable_tokenize=False,
            )
            assert jinja_conv[0]["content"] == "describe"
            assert jinja_seen[-1][0]["content"] == "describe"

            openai_model = "test_jinja_openai_copy"
            MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
                openai_model,
                MultimodalPlaceholderMetadata(
                    placeholder_map={"image": ph},
                    placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
                    placeholders_separator="",
                    content_format=ContentFormat.OPENAI,
                ),
            )
            try:
                apply_chat_template(
                    model_type=openai_model,
                    tokenizer=TransformersTokenizer(_JinjaTokenizer()),
                    processor=type("P", (), {"chat_template": None})(),
                    conversation=jinja_conv,
                    add_generation_prompt=False,
                    mm_placeholder_counts=[{ph: 1}],
                    chat_template="{{ messages }}",
                    enable_tokenize=False,
                )
                assert jinja_conv[0]["content"] == "describe"
                assert jinja_seen[-1][0]["content"] == [
                    {"type": "text", "text": "describe"},
                    {"type": "image"},
                ]
            finally:
                MULTIMODAL_PLACEHOLDER_REGISTRY.remove_placeholder_metadata(openai_model)
        finally:
            MULTIMODAL_PLACEHOLDER_REGISTRY.remove_placeholder_metadata(model_type)

    def test_explicit_jinja_template_takes_precedence(self):
        class NativeTokenizer:
            chat_template = None

            def __init__(self):
                self.captured = None

            def apply_chat_template(self, conversation, **kwargs):
                self.captured = (conversation, kwargs)
                return "jinja-rendered"

        conversation = [ConversationMessage(role="user", content="hello", media=[])]
        inner_tokenizer = NativeTokenizer()
        template = "{{ messages }}"

        result = apply_chat_template(
            model_type="kimi_linear",
            tokenizer=TransformersTokenizer(inner_tokenizer),
            processor=None,
            conversation=conversation,
            add_generation_prompt=True,
            mm_placeholder_counts=[{}],
            chat_template=template,
        )

        assert result == "jinja-rendered"
        _, captured_kwargs = inner_tokenizer.captured
        assert captured_kwargs["chat_template"] == template

    def test_the_native_renderer_is_used_only_without_any_jinja_template(self):
        from tensorrt_llm.inputs.utils import uses_tokenizer_native_renderer

        class NativeTokenizer:
            chat_template = None

            def apply_chat_template(self, conversation, **kwargs):
                return "native-rendered"

        class OverrideWithJinjaTokenizer(NativeTokenizer):
            # A Python override next to a Jinja template renders the Jinja template.
            chat_template = "{{ messages }}"

        class DefaultTokenizer:
            chat_template = None
            apply_chat_template = PreTrainedTokenizerBase.apply_chat_template

        class JinjaTokenizer(DefaultTokenizer):
            chat_template = "{{ messages }}"

        class Processor:
            chat_template = None

        class JinjaProcessor:
            chat_template = "{{ messages }}"

        native = NativeTokenizer()
        assert uses_tokenizer_native_renderer(native, None, None)
        assert uses_tokenizer_native_renderer(TransformersTokenizer(native), Processor(), None)
        assert not uses_tokenizer_native_renderer(native, None, "{{ messages }}")
        assert not uses_tokenizer_native_renderer(native, JinjaProcessor(), None)
        assert not uses_tokenizer_native_renderer(OverrideWithJinjaTokenizer(), None, None)
        assert not uses_tokenizer_native_renderer(DefaultTokenizer(), None, None)
        # The wrapper's own apply_chat_template only forwards to the tokenizer it wraps.
        assert not uses_tokenizer_native_renderer(
            TransformersTokenizer(JinjaTokenizer()), None, None
        )

    def test_missing_template_still_errors_without_native_override(self):
        class DefaultTokenizer:
            chat_template = None
            apply_chat_template = PreTrainedTokenizerBase.apply_chat_template

            def get_chat_template(self, *_args, **_kwargs):
                return None

        with pytest.raises(ValueError, match="No chat template found"):
            apply_chat_template(
                model_type="test_string_model",
                tokenizer=DefaultTokenizer(),
                processor=None,
                conversation=[ConversationMessage(role="user", content="hello", media=[])],
                add_generation_prompt=True,
                mm_placeholder_counts=[{}],
            )


class TestProcessorWithoutChatTemplate:
    """A processor that has no chat template must not hide the tokenizer's."""

    @staticmethod
    def _tokenizer(template):
        class JinjaTokenizer:
            chat_template = template

            def get_chat_template(self, chat_template=None, tools=None):
                return self.chat_template

            def apply_chat_template(self, **kwargs):
                # Return the template it was asked to render, so the result names the winner.
                return kwargs["chat_template"]

        return JinjaTokenizer()

    @staticmethod
    def _render(tokenizer, processor):
        return apply_chat_template(
            model_type="test_string_model",
            tokenizer=tokenizer,
            processor=processor,
            conversation=[ConversationMessage(role="user", content="hello", media=[])],
            add_generation_prompt=True,
            mm_placeholder_counts=[{}],
        )

    def test_falls_back_to_tokenizer_template(self):
        class Processor:
            chat_template = None

        tokenizer = self._tokenizer("{{ 'tokenizer template' }}")
        assert self._render(tokenizer, Processor()) == "{{ 'tokenizer template' }}"

    def test_processor_template_is_still_preferred(self):
        class Processor:
            chat_template = "{{ 'processor template' }}"

        tokenizer = self._tokenizer("{{ 'tokenizer template' }}")
        assert self._render(tokenizer, Processor()) == "{{ 'processor template' }}"


class TestServingChatTemplateGather:
    """Cover the asyncio.gather integration in the serving chat-template paths."""

    @pytest.mark.asyncio
    async def test_resource_governor_convert_messages(self, monkeypatch):
        from unittest.mock import Mock

        import tensorrt_llm.serve.resource_governor as rg

        server_config = object()
        input_processor = object()
        governor = rg.ResourceGovernor(
            resource_governor_queue=None,
            tokenizer=Mock(),
            model_config=Mock(),
            input_processor=input_processor,
            multimodal_server_config=server_config,
        )
        parsed_with = []

        async def fake_mm_coroutine():
            # parse_chat_messages_coroutines' coroutine yields
            # (mm_data, mm_embeddings).
            return ({"image": ["data"]}, None)

        def fake_parse(
            messages: list, model_config: object, multimodal_server_config: object, *, processor
        ) -> tuple:
            parsed_with.append((multimodal_server_config, processor))
            return [], fake_mm_coroutine(), [{}], None

        monkeypatch.setattr(rg, "parse_chat_messages_coroutines", fake_parse)
        # Must resolve the top-level model type, matching the serving call
        # sites (not the raw model_config.model_type).
        monkeypatch.setattr(rg, "resolve_top_level_model_type", lambda cfg: "resolved-model-type")

        captured = {}

        async def fake_async_apply(**kwargs):
            captured.update(kwargs)
            return [1, 2, 3]

        from tensorrt_llm.serve.render import chat as render_chat_module

        monkeypatch.setattr(render_chat_module, "async_apply_chat_template", fake_async_apply)

        token_ids = await governor._convert_messages(
            messages=[{"role": "user", "content": "hi"}],
            tool_dicts=None,
            add_generation_prompt=True,
            documents=None,
            chat_template=None,
            chat_template_kwargs=None,
        )

        # Returns only token_ids, not the (mm_data, mm_embeddings) tuple.
        assert token_ids == [1, 2, 3]
        # Uses the top-level resolver and forwards the real placeholder counts.
        assert captured["model_type"] == "resolved-model-type"
        assert captured["mm_placeholder_counts"] == [{}]
        # The server's embeddings limit and the model's input processor (its
        # video frame plan) reach the parser.
        assert parsed_with == [(server_config, input_processor)]

    @staticmethod
    def _stub_responses_rendering(monkeypatch, conversation, mm_result, item_order=None):
        """Stub what _create_input_tokens calls; capture the render kwargs."""
        import tensorrt_llm.serve.responses_utils as ru

        async def fake_create_input_messages(request, prev_msgs):
            return [{"role": "user", "content": "hi"}]

        async def fake_mm_coroutine():
            # Yields (mm_data, mm_embeddings), as the real coroutine does.
            return mm_result

        monkeypatch.setattr(ru, "_create_input_messages", fake_create_input_messages)
        monkeypatch.setattr(
            ru,
            "parse_chat_messages_coroutines",
            lambda messages, model_config, multimodal_server_config=None, *, processor: (
                conversation,
                fake_mm_coroutine(),
                [{}],
                item_order,
            ),
        )
        monkeypatch.setattr(ru, "resolve_top_level_model_type", lambda cfg: "resolved-model-type")
        monkeypatch.setattr(ru, "_get_chat_completion_function_tools", lambda tools: [])

        captured = {}

        async def fake_async_apply(**kwargs):
            captured.update(kwargs)
            return [1, 2, 3] if kwargs["enable_tokenize"] else "rendered prompt"

        from tensorrt_llm.serve.render import chat as render_chat_module

        monkeypatch.setattr(render_chat_module, "async_apply_chat_template", fake_async_apply)
        return ru, captured

    @staticmethod
    async def _create_responses_input(
        ru, *, tokenizer=None, input_processor=None, disaggregated_params=None
    ):
        from unittest.mock import Mock

        request = Mock()
        request.tools = None
        request.instructions = None
        request.store = False
        request.disaggregated_params = disaggregated_params
        if tokenizer is None:
            tokenizer = Mock()
            tokenizer.encode.return_value = [1, 2, 3]
        return await ru._create_input_tokens(
            request=request,
            prev_response=None,
            prev_msgs=None,
            conversation_store=None,
            enable_store=False,
            tokenizer=tokenizer,
            model_config=Mock(),
            processor=None,
            input_processor=input_processor,
        )

    @pytest.mark.asyncio
    async def test_responses_create_input_tokens_text_only(self, monkeypatch):
        """Text-only input is rendered to text and tokenized to ids, no media attached."""
        ru, captured = self._stub_responses_rendering(
            monkeypatch,
            conversation=[{"role": "user", "content": "hi", "media": []}],
            mm_result=(None, None),
        )

        assert await self._create_responses_input(ru) == [1, 2, 3]
        # The shared renderer produces the text and tokenizes it itself; only a template
        # that tokenizes natively hands back ids.
        assert captured["enable_tokenize"] is False

    @pytest.mark.asyncio
    async def test_responses_create_input_tokens_attaches_mm_data(self, monkeypatch):
        """Media is submitted as a text prompt that carries its multimodal data.

        The data dict is attached, not the (mm_data, mm_embeddings) gather
        tuple, and the prompt is left untokenized so that the model's input
        processor can expand each media placeholder.
        """
        item_order = [{"modality": "image", "index": 0, "placeholder": "<image>"}]
        ru, captured = self._stub_responses_rendering(
            monkeypatch,
            conversation=[
                {
                    "role": "user",
                    "content": "<image>hi",
                    "media": [{"modality": "image", "data": "data", "is_embedding": False}],
                }
            ],
            mm_result=({"image": ["data"]}, None),
            item_order=item_order,
        )

        inputs = await self._create_responses_input(ru)

        assert captured["enable_tokenize"] is False
        assert inputs == {
            "prompt": "rendered prompt",
            "multi_modal_data": {"image": ["data"]},
            "mm_item_order": item_order,
        }

    @pytest.mark.asyncio
    async def test_responses_create_input_tokens_uses_native_ids_for_mm_expansion(
        self, monkeypatch
    ):
        """Raw-media Responses requests use native IDs only when prefers_native_mm_token_ids."""
        from types import SimpleNamespace

        from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory

        class _NativeTokenizer:
            chat_template = None

            def apply_chat_template(self, conversation, **kwargs):
                return [1, 2, 3]

            def decode(self, ids, skip_special_tokens=False):
                assert skip_special_tokens is False
                return "<|im_start|>assistant\n<think></think>"

        raw_media = [{"modality": "image", "data": "data", "is_embedding": False}]
        ru, captured = self._stub_responses_rendering(
            monkeypatch,
            conversation=[{"role": "user", "content": "hi", "media": raw_media}],
            mm_result=({"image": ["data"]}, None),
        )
        supported = SimpleNamespace(prefers_native_mm_token_ids=True)
        tok = _NativeTokenizer()
        req = SimpleNamespace(
            tools=None,
            instructions=None,
            store=False,
            disaggregated_params=None,
            reasoning=None,
            request_id="r1",
            chat_template_kwargs=None,
        )
        inputs, template_text = await ru._render_input_tokens(
            request=req,
            prev_response=None,
            prev_msgs=None,
            conversation_store=None,
            enable_store=False,
            tokenizer=tok,
            model_config=SimpleNamespace(model_type="qwen4_exp"),
            processor=None,
            input_processor=supported,
        )
        assert captured["enable_tokenize"] is True
        assert inputs == {"prompt_token_ids": [1, 2, 3], "multi_modal_data": {"image": ["data"]}}
        assert template_text == "<|im_start|>assistant\n<think></think>"
        assert ReasoningParserFactory.resolve_prefilled_thinking("qwen4", template_text) is False

        # Kimi-style processor (supports_token_id_mm_expansion=True, prefers_native_mm_token_ids=False)
        # and layoutless disaggregated handles both stay on text rendering.
        for ip, disagg in (
            (
                SimpleNamespace(
                    supports_token_id_mm_expansion=True, prefers_native_mm_token_ids=False
                ),
                None,
            ),
            (
                supported,
                SimpleNamespace(
                    multimodal_embedding_handles=[{"tensor_size": [4, 8]}],
                    multimodal_input_layout=None,
                ),
            ),
        ):
            ru, captured = self._stub_responses_rendering(
                monkeypatch,
                conversation=[{"role": "user", "content": "hi", "media": raw_media}],
                mm_result=({"image": ["data"]}, None),
            )
            text_inputs = await self._create_responses_input(
                ru, tokenizer=tok, input_processor=ip, disaggregated_params=disagg
            )
            assert captured["enable_tokenize"] is False
            assert text_inputs == {
                "prompt": "rendered prompt",
                "multi_modal_data": {"image": ["data"]},
            }

        # Precomputed embeddings stay on text rendering even when the processor opts in.
        ru, captured = self._stub_responses_rendering(
            monkeypatch,
            conversation=[
                {
                    "role": "user",
                    "content": "hi",
                    "media": [{"modality": "image", "is_embedding": True}],
                }
            ],
            mm_result=(None, {"image": ["emb"]}),
        )
        emb_inputs = await self._create_responses_input(
            ru, tokenizer=tok, input_processor=supported
        )
        assert captured["enable_tokenize"] is False
        assert emb_inputs == {
            "prompt": "rendered prompt",
            "multi_modal_embeddings": {"image": ["emb"]},
        }

    def test_prefer_native_ids_for_chat_excludes_embeddings_and_layoutless_handles(self):
        from types import SimpleNamespace

        from tensorrt_llm.serve.render import prefer_native_ids_for_chat

        supported = SimpleNamespace(prefers_native_mm_token_ids=True)
        kimi_like = SimpleNamespace(
            supports_token_id_mm_expansion=True, prefers_native_mm_token_ids=False
        )
        text_conv = [{"role": "user", "content": "hi", "media": []}]
        raw_conv = [{"role": "user", "content": "hi", "media": [{"is_embedding": False}]}]
        emb_conv = [{"role": "user", "content": "hi", "media": [{"is_embedding": True}]}]
        layoutless = SimpleNamespace(
            multimodal_embedding_handles=[{"tensor_size": [4, 8]}],
            multimodal_input_layout=None,
        )
        with_layout = SimpleNamespace(
            multimodal_embedding_handles=[{"tensor_size": [4, 8]}],
            multimodal_input_layout=object(),
        )
        assert prefer_native_ids_for_chat(raw_conv, supported) is True
        assert prefer_native_ids_for_chat(raw_conv, kimi_like) is False
        assert prefer_native_ids_for_chat(emb_conv, supported) is False
        assert (
            prefer_native_ids_for_chat(raw_conv, supported, disaggregated_params=layoutless)
            is False
        )
        assert (
            prefer_native_ids_for_chat(text_conv, supported, disaggregated_params=layoutless)
            is False
        )
        assert (
            prefer_native_ids_for_chat(raw_conv, supported, disaggregated_params=with_layout)
            is True
        )
