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
"""MistralTokenizer over a Tekken vocabulary: pickling, streaming detokenization, guided-decoding
vocabulary, IDs-only Tekken chat rendering, and opt-in v15 per-message caching."""

import copy
import pickle
from array import array
from importlib.metadata import PackageNotFoundError

import pytest
from test_common.mistral_tekken import (
    load_tekken,
    mistral_reference_chat_ids,
    write_synthetic_v15_tekken,
)

from tensorrt_llm._torch.models.checkpoints.mistral import tokenizer as mistral_tokenizer_mod
from tensorrt_llm._torch.models.checkpoints.mistral.tokenizer import MistralTokenizer

pytestmark = pytest.mark.cpu_only

PROMPT = "The capital of France is"

_FAST_PATH_SKIP = pytest.mark.skipif(
    not mistral_tokenizer_mod._is_supported_mistral_common(),
    reason=(
        "fast Mistral chat path supports mistral-common up to "
        f"{mistral_tokenizer_mod._MAX_FAST_MISTRAL_COMMON_MINOR}"
    ),
)


def _has_json_schema_support() -> bool:
    from mistral_common.protocol.instruct import request as mistral_request

    return hasattr(mistral_request, "JsonSchema")


# None of these paths depends on the Tekken version: the file mistral-common ships.
@pytest.fixture(scope="module")
def tokenizer():
    return load_tekken("bundled")


@pytest.fixture(scope="module")
def v15_tekken_path(tmp_path_factory):
    return write_synthetic_v15_tekken(tmp_path_factory.mktemp("tekken_v15"))


@pytest.fixture(scope="module")
def _v15_tokenizer_module(v15_tekken_path):
    return MistralTokenizer.from_pretrained(str(v15_tekken_path), enable_message_cache=True)


@pytest.fixture
def v15_tokenizer(_v15_tokenizer_module):
    _v15_tokenizer_module.enable_message_cache = True
    _v15_tokenizer_module._cached_chat_encoder = None
    _v15_tokenizer_module._msg_token_cache.clear()
    return _v15_tokenizer_module


def _text(tokenizer, text):
    return tokenizer.tokenizer.encode(text, bos=False, eos=False)


@pytest.mark.parametrize("serializer", ["pickle", "cloudpickle"])
@pytest.mark.parametrize("enable_message_cache", [False, True])
def test_pickle_round_trip_keeps_the_class(tokenizer, serializer, enable_message_cache):
    module = pickle if serializer == "pickle" else pytest.importorskip("cloudpickle")
    source = (
        MistralTokenizer(tokenizer.transformers_tokenizer, enable_message_cache=True)
        if enable_message_cache
        else tokenizer
    )
    restored = module.loads(module.dumps(source))
    assert type(restored) is MistralTokenizer
    assert type(restored.tokenizer) is type(source.tokenizer)
    assert restored.enable_message_cache is enable_message_cache
    ids = source.encode(PROMPT)
    assert ids[0] == source.bos_token_id
    assert restored.encode(PROMPT) == restored.encode(PROMPT, add_special_tokens=True) == ids
    assert restored.decode(ids, skip_special_tokens=True) == PROMPT
    assert restored.vocab_size == source.vocab_size
    assert all(isinstance(piece, str) for piece in restored._vocab_dict)


@pytest.mark.parametrize("skip_special_tokens", [False, True])
def test_streaming_matches_decode(tokenizer, skip_special_tokens):
    """Without skip_special_tokens, streamed text equals decode(); skipping them drops every
    control token but [TOOL_CALLS]. Characters split over tokens come back whole."""
    names = ["[TOOL_CALLS]", "[INST]", "[/INST]"]
    if "[THINK]" in tokenizer.tokenizer._special_tokens_reverse_vocab:
        names = ["[THINK]", "[/THINK]"] + names
    ids = []
    for name in names:
        ids += [tokenizer.tokenizer.get_control_token(name)]
        ids += _text(tokenizer, f" 巴黎 São Paulo 🙂 {name[1:3]}")
    expected = tokenizer.decode(ids, skip_special_tokens=False)
    assert all(name in expected for name in names)
    assert "🙂" in expected and "�" not in expected
    if skip_special_tokens:
        for name in names:
            if name != "[TOOL_CALLS]":
                expected = expected.replace(name, "")

    text, states = "", None
    for i, token_id in enumerate(ids):
        text, states = tokenizer.decode_incrementally(
            [token_id],
            prev_text=text,
            states=states,
            flush=i == len(ids) - 1,
            skip_special_tokens=skip_special_tokens,
        )
    assert text == expected
    tokens = tokenizer.convert_ids_to_tokens(_text(tokenizer, "🙂🙂"), skip_special_tokens)
    assert tokenizer.convert_tokens_to_string(tokens, skip_special_tokens) == "🙂🙂"


def test_the_grammar_vocabulary_it_describes(tokenizer):
    """xgrammar gets each token's raw bytes and control tokens as empty strings, which it never
    selects; llguidance's tokenizer covers the model's padded vocabulary."""
    tekken = tokenizer.tokenizer
    assert tokenizer.describes_grammar_vocabulary
    info = tokenizer.xgrammar_tokenizer_info()
    vocab = info["encoded_vocab"]
    assert info["stop_token_ids"] == [tokenizer.eos_token_id]
    assert len(vocab) == tekken.n_words
    assert set(vocab[: tekken.num_special_tokens]) == {""}
    text = "巴黎 São Paulo 🙂"
    assert b"".join(vocab[i] for i in _text(tokenizer, text)) == text.encode()
    n_vocab = tekken.n_words + 96
    assert tokenizer.llguidance_tokenizer(n_vocab).vocab_size == n_vocab


@_FAST_PATH_SKIP
def test_ids_only_chat_encoder_matches_bundled_v3_and_preserves_decode(tokenizer):
    """IDs-only Tekken chat rendering works on older Tekken versions and preserves decode."""
    assert tokenizer.version < 15
    assert tokenizer._render_ids_only is True
    assert tokenizer._supports_v15_cache is False
    assert tokenizer._chat_encoder is not tokenizer.grid_only_mistral
    assert (
        tokenizer._chat_encoder.instruct_tokenizer.decode is mistral_tokenizer_mod._omit_prompt_text
    )
    assert (
        tokenizer.grid_only_mistral.instruct_tokenizer.decode
        is not mistral_tokenizer_mod._omit_prompt_text
    )
    assert tokenizer.instruct.decode is not mistral_tokenizer_mod._omit_prompt_text

    long_prompt = "Shared bundled Tekken v3 prompt segment. " * 10
    assert len(long_prompt) >= 256
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": long_prompt},
    ]
    ref = mistral_reference_chat_ids(tokenizer, messages)
    assert tokenizer.render_chat(messages) == ref
    # The shallow copy keeps _omit_prompt_text off self.instruct.
    assert "Shared bundled Tekken v3" in tokenizer.instruct.decode(ref)
    assert "Shared bundled Tekken v3" in tokenizer.decode(ref, skip_special_tokens=True)


@_FAST_PATH_SKIP
@pytest.mark.parametrize("enable_message_cache", [False, True])
def test_v15_message_cache_matches_mistral_common(v15_tokenizer, enable_message_cache):
    """V15 IDs-only encoder and opt-in message cache match mistral-common bit-for-bit."""
    assert v15_tokenizer.version == 15
    assert v15_tokenizer._render_ids_only is True
    assert v15_tokenizer._supports_v15_cache is True
    # Text-only v15 Tekken has no image section, so grid_only_mistral returns self.mistral.
    assert v15_tokenizer.grid_only_mistral is v15_tokenizer.mistral
    assert v15_tokenizer._chat_encoder is not v15_tokenizer.grid_only_mistral
    assert v15_tokenizer.instruct.decode is not mistral_tokenizer_mod._omit_prompt_text

    v15_tokenizer.enable_message_cache = enable_message_cache
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Lookup key in store",
                "parameters": {"type": "object", "properties": {"k": {"type": "string"}}},
            },
        }
    ]
    long_text = "Shared multi-turn context segment for Tekken BPE encoding. " * 10
    assert len(long_text) >= 256
    messages = [
        {"role": "system", "content": "You are concise and accurate."},
        {"role": "user", "content": f"First user prompt: {long_text}"},
        {
            "role": "assistant",
            "reasoning_content": "Need to call lookup before answering.",
            "tool_calls": [
                {
                    "id": "call12345",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"k":"a"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call12345", "name": "lookup", "content": '{"val": 123}'},
        {
            "role": "assistant",
            "reasoning_content": "Tool returned 123.",
            "content": "The value is 123.",
        },
        {"role": "user", "content": f"Follow-up prompt reusing history: {long_text}"},
    ]

    ref = mistral_reference_chat_ids(v15_tokenizer, messages, tools=tools, reasoning_effort="high")
    cold = v15_tokenizer.render_chat(
        messages, tools=tools, chat_template_kwargs={"reasoning_effort": "high"}
    )
    assert cold == ref
    assert "First user prompt:" in v15_tokenizer.instruct.decode(ref)

    if not enable_message_cache:
        assert len(v15_tokenizer._msg_token_cache._entries) == 0
        return

    assert len(v15_tokenizer._msg_token_cache._entries) == len(messages)
    assert all(
        isinstance(v, array) and v.typecode == "i"
        for v in v15_tokenizer._msg_token_cache._entries.values()
    )

    # Mutating the returned list must not alter cached arrays.
    cold.append(-999)

    # Count underlying Tekken encode calls during the warm render to prove cache hits.
    chat_tok = v15_tokenizer._chat_encoder.instruct_tokenizer.tokenizer
    orig_encode = chat_tok.encode
    encode_calls = 0

    def counting_encode(*args, **kwargs):
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(*args, **kwargs)

    chat_tok.encode = counting_encode
    warm = v15_tokenizer.render_chat(
        messages, tools=tools, chat_template_kwargs={"reasoning_effort": "high"}
    )
    assert warm == ref
    assert warm is not cold
    assert encode_calls == 0


@_FAST_PATH_SKIP
def test_v15_message_cache_key_isolation(v15_tokenizer):
    """Per-message cache isolates tools, non-finite numbers, settings, calls, prefix, and system."""
    from mistral_common.exceptions import (
        InvalidAssistantMessageException,
        InvalidSystemPromptException,
    )
    from mistral_common.protocol.instruct.chunk import TextChunk, ThinkChunk
    from mistral_common.protocol.instruct.messages import (
        AssistantMessage,
        SystemMessage,
        UserMessage,
    )
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    # 1. Differing tools, including non-finite floats vs None in parameter schemas.
    base_user = [{"role": "user", "content": "Call a tool."}]

    def _tool(name, default_value=None, include_default=False):
        prop = {"type": "number"}
        if include_default:
            prop["default"] = default_value
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": {"type": "object", "properties": {"x": prop}},
                },
            }
        ]

    tool_a = _tool("alpha")
    tool_b = _tool("beta")
    tool_inf = _tool("alpha", float("inf"), include_default=True)
    tool_neg_inf = _tool("alpha", float("-inf"), include_default=True)
    tool_nan = _tool("alpha", float("nan"), include_default=True)
    tool_none = _tool("alpha", None, include_default=True)

    toks_no_tools = v15_tokenizer.render_chat(base_user)
    toks_tool_a = v15_tokenizer.render_chat(base_user, tools=tool_a)
    toks_tool_b = v15_tokenizer.render_chat(base_user, tools=tool_b)
    toks_inf = v15_tokenizer.render_chat(base_user, tools=tool_inf)
    toks_neg_inf = v15_tokenizer.render_chat(base_user, tools=tool_neg_inf)
    toks_nan = v15_tokenizer.render_chat(base_user, tools=tool_nan)
    toks_none = v15_tokenizer.render_chat(base_user, tools=tool_none)

    assert toks_no_tools == mistral_reference_chat_ids(v15_tokenizer, base_user)
    assert toks_tool_a == mistral_reference_chat_ids(v15_tokenizer, base_user, tools=tool_a)
    assert toks_tool_b == mistral_reference_chat_ids(v15_tokenizer, base_user, tools=tool_b)
    assert toks_inf == mistral_reference_chat_ids(v15_tokenizer, base_user, tools=tool_inf)
    assert toks_neg_inf == mistral_reference_chat_ids(v15_tokenizer, base_user, tools=tool_neg_inf)
    assert toks_nan == mistral_reference_chat_ids(v15_tokenizer, base_user, tools=tool_nan)
    assert toks_none == mistral_reference_chat_ids(v15_tokenizer, base_user, tools=tool_none)
    assert len({tuple(toks_no_tools), tuple(toks_tool_a), tuple(toks_tool_b)}) == 3
    assert len({tuple(toks_inf), tuple(toks_neg_inf), tuple(toks_nan), tuple(toks_none)}) == 4

    # 2. Differing ModelSettings: fixture declares default "none", so unset renders as "none".
    toks_effort_none = v15_tokenizer.render_chat(
        base_user, chat_template_kwargs={"reasoning_effort": "none"}
    )
    toks_effort_high = v15_tokenizer.render_chat(
        base_user, chat_template_kwargs={"reasoning_effort": "high"}
    )
    assert toks_effort_none == mistral_reference_chat_ids(
        v15_tokenizer, base_user, reasoning_effort="none"
    )
    assert toks_effort_high == mistral_reference_chat_ids(
        v15_tokenizer, base_user, reasoning_effort="high"
    )
    assert toks_no_tools == toks_effort_none
    assert toks_effort_none != toks_effort_high

    # 3. Distinct assistant tool-call names/arguments and tool-message contents never collide,
    # and long tool_call_id/name values never enter the cache keys.
    v15_tokenizer._msg_token_cache.clear()
    variants = [
        ("alpha", '{"k": 1}', "result_one"),
        ("alpha", '{"k": 2}', "result_one"),
        ("beta", '{"k": 1}', "result_one"),
        ("alpha", '{"k": 1}', "result_two"),
    ]
    rendered_variants = []
    for fn_name, fn_args, tool_content in variants:
        msgs = [
            {"role": "user", "content": "Run lookup"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_aaaa",
                        "type": "function",
                        "function": {"name": fn_name, "arguments": fn_args},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_aaaa", "name": fn_name, "content": tool_content},
        ]
        toks = v15_tokenizer.render_chat(msgs, tools=tool_a)
        assert toks == mistral_reference_chat_ids(v15_tokenizer, msgs, tools=tool_a)
        rendered_variants.append(tuple(toks))
    assert len(set(rendered_variants)) == len(variants)

    long_id = "id_" + ("x" * 65536)
    max_name = "fn_" + ("y" * 61)
    long_id_msgs = [
        {"role": "user", "content": "Run lookup"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": long_id,
                    "type": "function",
                    "function": {"name": "alpha", "arguments": '{"k": 1}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": long_id, "name": max_name, "content": "result_one"},
    ]
    assert v15_tokenizer.render_chat(long_id_msgs, tools=tool_a) == mistral_reference_chat_ids(
        v15_tokenizer, long_id_msgs, tools=tool_a
    )
    for cache_key in v15_tokenizer._msg_token_cache._entries:
        for item in cache_key:
            if isinstance(item, (str, bytes)):
                assert len(item) <= 32

    # 4. ThinkChunk(closed=False) vs ThinkChunk(closed=True) on AssistantMessage(prefix=True).
    req_open = ChatCompletionRequest(
        messages=[
            UserMessage(content="Think about this"),
            AssistantMessage(content=[ThinkChunk(thinking="step 1", closed=False)], prefix=True),
        ]
    )
    req_closed = ChatCompletionRequest(
        messages=[
            UserMessage(content="Think about this"),
            AssistantMessage(content=[ThinkChunk(thinking="step 1", closed=True)], prefix=True),
        ]
    )
    toks_open = v15_tokenizer._chat_encoder.encode_chat_completion(req_open).tokens
    toks_closed = v15_tokenizer._chat_encoder.encode_chat_completion(req_closed).tokens
    assert toks_open == v15_tokenizer.mistral.encode_chat_completion(req_open).tokens
    assert toks_closed == v15_tokenizer.mistral.encode_chat_completion(req_closed).tokens
    assert toks_open != toks_closed

    # 5. AssistantMessage(prefix=True) vs prefix=False with identical content, tool_calls, and
    # is_before_last_user=False: prefix=True omits EOS, prefix=False appends EOS.
    call_spec = [
        {
            "id": "call_pref",
            "type": "function",
            "function": {"name": "alpha", "arguments": '{"k": 1}'},
        }
    ]
    prefix_msgs = [
        {"role": "user", "content": "Say hello"},
        {"role": "assistant", "content": "Hello", "tool_calls": call_spec},
    ]
    non_prefix_msgs = [
        *prefix_msgs,
        {"role": "tool", "tool_call_id": "call_pref", "name": "alpha", "content": "ok"},
    ]
    toks_prefix = v15_tokenizer.render_chat(
        prefix_msgs,
        tools=tool_a,
        add_generation_prompt=False,
        chat_template_kwargs={"continue_final_message": True},
    )
    toks_non_prefix = v15_tokenizer.render_chat(non_prefix_msgs, tools=tool_a)
    assert toks_prefix == mistral_reference_chat_ids(
        v15_tokenizer, prefix_msgs, tools=tool_a, continue_final_message=True
    )
    assert toks_non_prefix == mistral_reference_chat_ids(
        v15_tokenizer, non_prefix_msgs, tools=tool_a
    )
    assert toks_prefix[-1] != v15_tokenizer.eos_token_id
    assert toks_non_prefix[len(toks_prefix)] == v15_tokenizer.eos_token_id

    # Re-sending a cached prefix=True assistant message in a non-final position still fails.
    invalid_prefix_req = ChatCompletionRequest(
        messages=[
            UserMessage(content="Say hello"),
            AssistantMessage(content="Hello", prefix=True),
            UserMessage(content="Trailing user"),
        ]
    )
    with pytest.raises(InvalidAssistantMessageException):
        v15_tokenizer._chat_encoder.encode_chat_completion(invalid_prefix_req)
    with pytest.raises(InvalidAssistantMessageException):
        v15_tokenizer.mistral.encode_chat_completion(invalid_prefix_req)

    # 6. Distinct SystemMessages do not collide; ThinkChunk in SystemMessage still fails.
    sys_a = [
        {"role": "system", "content": "Respond in French."},
        {"role": "user", "content": "Hi"},
    ]
    sys_b = [
        {"role": "system", "content": "Respond in Japanese."},
        {"role": "user", "content": "Hi"},
    ]
    toks_sys_a = v15_tokenizer.render_chat(sys_a)
    toks_sys_b = v15_tokenizer.render_chat(sys_b)
    assert toks_sys_a == mistral_reference_chat_ids(v15_tokenizer, sys_a)
    assert toks_sys_b == mistral_reference_chat_ids(v15_tokenizer, sys_b)
    assert toks_sys_a != toks_sys_b

    bad_sys_req = ChatCompletionRequest(
        messages=[
            SystemMessage(content=[ThinkChunk(thinking="secret"), TextChunk(text="rule")]),
            UserMessage(content="Hi"),
        ]
    )
    with pytest.raises(InvalidSystemPromptException):
        v15_tokenizer._chat_encoder.encode_chat_completion(bad_sys_req)
    with pytest.raises(InvalidSystemPromptException):
        v15_tokenizer.mistral.encode_chat_completion(bad_sys_req)


def test_tools_settings_digest_preserves_nested_key_order():
    """Settings digest sorts only top-level setting names to keep nested JSON schema order."""

    class _FakeSettings:
        def __init__(self, payload):
            self._payload = payload

        def model_dump(self, *, exclude_none=True):
            del exclude_none
            return self._payload

    s_ab = _FakeSettings(
        {
            "response_format": {"type": "json_schema", "schema": {"a": 1, "b": 2}},
            "reasoning_effort": "high",
        }
    )
    s_ba = _FakeSettings(
        {
            "reasoning_effort": "high",
            "response_format": {"type": "json_schema", "schema": {"b": 2, "a": 1}},
        }
    )
    s_top_reordered = _FakeSettings(
        {
            "reasoning_effort": "high",
            "response_format": {"type": "json_schema", "schema": {"a": 1, "b": 2}},
        }
    )
    d_ab = mistral_tokenizer_mod._tools_settings_digest(None, s_ab)
    d_ba = mistral_tokenizer_mod._tools_settings_digest(None, s_ba)
    d_top = mistral_tokenizer_mod._tools_settings_digest(None, s_top_reordered)
    assert d_ab == d_top
    assert d_ab != d_ba


@_FAST_PATH_SKIP
@pytest.mark.skipif(
    not _has_json_schema_support(),
    reason="response_format JSON schema requires mistral-common >= 1.13.0",
)
def test_v15_message_cache_json_schema_order_and_nan(tmp_path):
    """Real ModelSettings(json_schema=...) preserves nested property order and NaN vs None."""
    from mistral_common.protocol.instruct.request import ModelSettings

    path = write_synthetic_v15_tekken(tmp_path, with_json_schema=True)
    tok = MistralTokenizer.from_pretrained(str(path), enable_message_cache=True)

    schema_ab = {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    }
    schema_ba = {
        "type": "object",
        "properties": {"b": {"type": "integer"}, "a": {"type": "string"}},
        "required": ["a", "b"],
    }
    schema_nan = {
        "type": "object",
        "properties": {"score": {"type": "number", "default": float("nan")}},
    }
    schema_none = {
        "type": "object",
        "properties": {"score": {"type": "number", "default": None}},
    }
    assert mistral_tokenizer_mod._tools_settings_digest(
        None, ModelSettings(json_schema=schema_nan)
    ) != mistral_tokenizer_mod._tools_settings_digest(None, ModelSettings(json_schema=schema_none))

    msgs = [{"role": "user", "content": "Return JSON."}]
    rf_ab = {"type": "json_schema", "json_schema": {"name": "pair", "schema": schema_ab}}
    rf_ba = {"type": "json_schema", "json_schema": {"name": "pair", "schema": schema_ba}}
    rf_nan = {"type": "json_schema", "json_schema": {"name": "score", "schema": schema_nan}}
    rf_none = {"type": "json_schema", "json_schema": {"name": "score", "schema": schema_none}}

    toks_ab = tok.render_chat(msgs, chat_template_kwargs={"response_format": rf_ab})
    toks_ba = tok.render_chat(msgs, chat_template_kwargs={"response_format": rf_ba})
    toks_nan = tok.render_chat(msgs, chat_template_kwargs={"response_format": rf_nan})
    toks_none = tok.render_chat(msgs, chat_template_kwargs={"response_format": rf_none})

    assert toks_ab == mistral_reference_chat_ids(tok, msgs, response_format=rf_ab)
    assert toks_ba == mistral_reference_chat_ids(tok, msgs, response_format=rf_ba)
    assert toks_nan == mistral_reference_chat_ids(tok, msgs, response_format=rf_nan)
    assert toks_none == mistral_reference_chat_ids(tok, msgs, response_format=rf_none)
    assert toks_ab != toks_ba
    assert toks_nan != toks_none


@_FAST_PATH_SKIP
def test_v15_message_cache_multiturn_reuse(v15_tokenizer):
    """Subsequent turns reuse earlier system, user-with-tools, assistant, and tool messages."""
    from mistral_common.protocol.instruct.chunk import ThinkChunk
    from mistral_common.protocol.instruct.messages import (
        AssistantMessage,
        SystemMessage,
        ToolMessage,
        UserMessage,
    )
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall

    # Instrument the base instruct encoders before _chat_encoder wraps them with the cache.
    base_instruct = copy.copy(v15_tokenizer.instruct)
    orig_user = base_instruct.encode_user_message
    orig_tool = base_instruct.encode_tool_message
    orig_assistant = base_instruct.encode_assistant_message
    orig_system = base_instruct.encode_system_message
    misses = {"system": [], "user": [], "tool": [], "assistant": []}

    def tracked_system(message):
        misses["system"].append(message.content)
        return orig_system(message)

    def tracked_user(message, available_tools, is_last, is_first, **kwargs):
        misses["user"].append((message.content, is_first))
        return orig_user(message, available_tools, is_last, is_first, **kwargs)

    def tracked_tool(message, is_before_last_user_message):
        misses["tool"].append(message.content)
        return orig_tool(message, is_before_last_user_message)

    def tracked_assistant(message, is_before_last_user_message):
        misses["assistant"].append(message.content)
        return orig_assistant(
            message=message, is_before_last_user_message=is_before_last_user_message
        )

    base_instruct.encode_system_message = tracked_system
    base_instruct.encode_user_message = tracked_user
    base_instruct.encode_tool_message = tracked_tool
    base_instruct.encode_assistant_message = tracked_assistant
    mistral_tokenizer_mod._install_v15_message_cache(base_instruct, v15_tokenizer._msg_token_cache)
    encoder = type(v15_tokenizer.mistral)(
        base_instruct,
        v15_tokenizer.mistral._chat_completion_request_validator,
        v15_tokenizer.mistral._instruct_request_normalizer,
    )

    tools = [
        Tool(
            function=Function(
                name="lookup",
                parameters={"type": "object", "properties": {"id": {"type": "integer"}}},
            )
        )
    ]
    sys1 = SystemMessage(content="Be concise.")
    user1 = UserMessage(content="Find item 42.")
    asst1 = AssistantMessage(
        content=[ThinkChunk(thinking="Let me look up item 42.", closed=True)],
        tool_calls=[
            ToolCall(id="call_42", function=FunctionCall(name="lookup", arguments='{"id": 42}'))
        ],
    )
    tool1 = ToolMessage(tool_call_id="call_42", name="lookup", content='{"found": true}')
    user2 = UserMessage(content="Now summarize it.")
    asst2 = AssistantMessage(content="Item 42 was found.")
    user3 = UserMessage(content="Thanks!")

    # Turn 1 populates the cache for system, user1 (with tools), asst1, and tool1.
    turn1 = ChatCompletionRequest(messages=[sys1, user1, asst1, tool1], tools=tools)
    assert (
        encoder.encode_chat_completion(turn1).tokens
        == v15_tokenizer.mistral.encode_chat_completion(turn1).tokens
    )
    assert misses == {
        "system": ["Be concise."],
        "user": [("Find item 42.", True)],
        "tool": ['{"found": true}'],
        "assistant": [asst1.content],
    }

    # Turn 2 appends user2; all four prior messages hit the cache despite last_user_idx moving.
    for bucket in misses.values():
        bucket.clear()
    turn2 = ChatCompletionRequest(messages=[sys1, user1, asst1, tool1, user2], tools=tools)
    assert (
        encoder.encode_chat_completion(turn2).tokens
        == v15_tokenizer.mistral.encode_chat_completion(turn2).tokens
    )
    assert misses == {
        "system": [],
        "user": [("Now summarize it.", False)],
        "tool": [],
        "assistant": [],
    }

    # Turn 3 appends asst2 and user3; all five prior messages hit the cache.
    for bucket in misses.values():
        bucket.clear()
    turn3 = ChatCompletionRequest(
        messages=[sys1, user1, asst1, tool1, user2, asst2, user3], tools=tools
    )
    assert (
        encoder.encode_chat_completion(turn3).tokens
        == v15_tokenizer.mistral.encode_chat_completion(turn3).tokens
    )
    assert misses == {
        "system": [],
        "user": [("Thanks!", False)],
        "tool": [],
        "assistant": ["Item 42 was found."],
    }


@pytest.mark.parametrize(
    ("raw_version", "expected"),
    [
        ("1.12.0", True),
        ("1.13.1", True),
        ("1.13.2", True),
        ("1.11.2", False),
        ("1.14.0.dev0", False),
        ("1.14.0rc1", False),
        ("1.14.0", False),
        ("2.0.0rc1", False),
        ("not a version", False),
        (None, False),
    ],
)
def test_is_supported_mistral_common_version_bounds(monkeypatch, raw_version, expected):
    """Version gate accepts only verified 1.12-1.13 minor lines and rejects unknown versions."""

    def fake_package_version(_pkg):
        if raw_version is None:
            raise PackageNotFoundError("mistral-common")
        return raw_version

    monkeypatch.setattr(mistral_tokenizer_mod, "package_version", fake_package_version)
    assert mistral_tokenizer_mod._is_supported_mistral_common() is expected


@pytest.mark.parametrize(
    ("raw_version", "expected_log_token"),
    [("1.14.0", "1.14.0"), (None, "unknown")],
)
def test_v15_fast_path_version_and_signature_gating(
    v15_tekken_path, v15_tokenizer, monkeypatch, raw_version, expected_log_token
):
    """Unsupported mistral-common versions and changed signatures fall back cleanly."""
    logs = []
    monkeypatch.setattr(
        mistral_tokenizer_mod.logger, "info_once", lambda msg, key: logs.append((key, msg))
    )

    def fake_package_version(_pkg):
        if raw_version is None:
            raise PackageNotFoundError("mistral-common")
        return raw_version

    monkeypatch.setattr(mistral_tokenizer_mod, "package_version", fake_package_version)
    gated = MistralTokenizer.from_pretrained(str(v15_tekken_path), enable_message_cache=True)
    assert gated._render_ids_only is False
    assert gated._supports_v15_cache is False
    assert gated._chat_encoder is gated.grid_only_mistral
    assert any(expected_log_token in msg for _, msg in logs)
    assert gated.render_chat([{"role": "user", "content": "Hello"}]) == mistral_reference_chat_ids(
        gated, [{"role": "user", "content": "Hello"}]
    )

    # Restore package_version and check signature gating when mistral-common is supported.
    monkeypatch.undo()
    if not mistral_tokenizer_mod._is_supported_mistral_common():
        return
    mutated = copy.copy(v15_tokenizer.instruct)
    orig_encode_tool = mutated.encode_tool_message

    def encode_tool_v2_sig(message, is_before_last_user_message, *, media_encoding_policy):
        del media_encoding_policy
        return orig_encode_tool(message, is_before_last_user_message)

    mutated.encode_tool_message = encode_tool_v2_sig
    assert mistral_tokenizer_mod._supports_v15_message_cache(mutated) is False


@_FAST_PATH_SKIP
def test_v15_message_cache_eviction_and_accounting(v15_tokenizer, monkeypatch):
    """Per-message cache enforces entry and token bounds, skips oversized entries, and stays exact."""
    cache = v15_tokenizer._msg_token_cache

    def _assert_accounting():
        assert cache._tokens == sum(len(v) for v in cache._entries.values())

    m1 = [{"role": "user", "content": "alpha one"}]
    m2 = [{"role": "user", "content": "beta two"}]
    m3 = [{"role": "user", "content": "gamma three"}]

    # 1. Entry-limit LRU eviction: promote m1 before inserting m3 so cache evicts m2.
    monkeypatch.setattr(mistral_tokenizer_mod, "_MSG_TOKEN_CACHE_MAX_ENTRIES", 2)
    monkeypatch.setattr(mistral_tokenizer_mod, "_MSG_TOKEN_CACHE_MAX_TOKENS", 10_000)
    t1 = v15_tokenizer.render_chat(m1)
    k1 = next(iter(cache._entries))
    t2 = v15_tokenizer.render_chat(m2)
    k2 = [k for k in cache._entries if k != k1][0]
    assert v15_tokenizer.render_chat(m1) == t1  # promote m1 to MRU
    t3 = v15_tokenizer.render_chat(m3)
    assert len(cache._entries) == 2
    assert k1 in cache._entries and k2 not in cache._entries
    _assert_accounting()
    assert v15_tokenizer.render_chat(m2) == mistral_reference_chat_ids(v15_tokenizer, m2) == t2
    _assert_accounting()

    # 2. Token-limit eviction: budget fits one message (minus BOS) but not two.
    cache.clear()
    msg_tok_len = len(t1) - 1
    monkeypatch.setattr(mistral_tokenizer_mod, "_MSG_TOKEN_CACHE_MAX_ENTRIES", 100)
    monkeypatch.setattr(mistral_tokenizer_mod, "_MSG_TOKEN_CACHE_MAX_TOKENS", msg_tok_len + 1)
    assert v15_tokenizer.render_chat(m1) == t1
    assert v15_tokenizer.render_chat(m3) == t3
    assert len(cache._entries) == 1
    assert k1 not in cache._entries
    assert cache._tokens <= msg_tok_len + 1
    _assert_accounting()
    assert v15_tokenizer.render_chat(m1) == mistral_reference_chat_ids(v15_tokenizer, m1)
    _assert_accounting()

    # 3. Cache skips an oversized single message and keeps existing entries intact.
    before_keys = list(cache._entries)
    before_tokens = cache._tokens
    m_big = [{"role": "user", "content": "oversized payload " * 20}]
    assert v15_tokenizer.render_chat(m_big) == mistral_reference_chat_ids(v15_tokenizer, m_big)
    assert list(cache._entries) == before_keys
    assert cache._tokens == before_tokens
    _assert_accounting()


def test_chat_tekken_handles_long_text_and_surrogates(v15_tokenizer):
    """_chat_tekken matches Tekkenizer.encode bit-for-bit on long text and lone surrogates."""
    raw = v15_tokenizer.tokenizer
    wrapped = mistral_tokenizer_mod._chat_tekken(raw)
    long_text = "Tekken NumPy offset verification 巴黎 🙂 " * 20
    assert len(long_text) >= 256
    assert wrapped.encode(long_text, bos=False, eos=False) == raw.encode(
        long_text, bos=False, eos=False
    )
    surrogate_text = ("abc " * 80) + "\ud800"
    assert wrapped.encode(surrogate_text, bos=False, eos=False) == raw.encode(
        surrogate_text, bos=False, eos=False
    )
