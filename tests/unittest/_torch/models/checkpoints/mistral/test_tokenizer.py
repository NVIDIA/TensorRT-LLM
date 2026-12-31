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
vocabulary, and v15 fast chat rendering with per-message caching."""

import json
import pickle

import pytest
from test_common.mistral_tekken import bundled_tekken_file, load_tekken

from tensorrt_llm._torch.models.checkpoints.mistral import tokenizer as mistral_tokenizer_mod
from tensorrt_llm._torch.models.checkpoints.mistral.tokenizer import MistralTokenizer

pytestmark = pytest.mark.cpu_only

PROMPT = "The capital of France is"


# None of these paths depends on the Tekken version: the file mistral-common ships.
@pytest.fixture(scope="module")
def tokenizer():
    return load_tekken("bundled")


def _make_v15_tekken_path(tmp_path):
    """Build a v15 Tekken JSON file from mistral-common's bundled vocabulary."""
    from mistral_common.tokens.tokenizers.base import SpecialTokens
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    data = json.loads(bundled_tekken_file().read_text())
    data["config"]["version"] = "v15"
    special_tokens = [dict(tok) for tok in Tekkenizer.DEPRECATED_SPECIAL_TOKENS]
    existing = {tok["token_str"] for tok in special_tokens}
    next_rank = max(tok["rank"] for tok in special_tokens) + 1
    for tok_enum in SpecialTokens:
        if tok_enum.value not in existing:
            special_tokens.append(
                {"rank": next_rank, "token_str": tok_enum.value, "is_control": True}
            )
            existing.add(tok_enum.value)
            next_rank += 1
    data["special_tokens"] = special_tokens
    data["model_settings_builder"] = {
        "reasoning_effort": {
            "type": "enum",
            "accepts_none": True,
            "default": None,
            "values": ["none", "high"],
        }
    }
    path = tmp_path / "tekken_v15.json"
    path.write_text(json.dumps(data))
    return path


@pytest.fixture(scope="module")
def v15_tekken_path(tmp_path_factory):
    return _make_v15_tekken_path(tmp_path_factory.mktemp("tekken_v15"))


@pytest.fixture
def v15_tokenizer(v15_tekken_path):
    return MistralTokenizer.from_pretrained(str(v15_tekken_path))


def _text(tokenizer, text):
    return tokenizer.tokenizer.encode(text, bos=False, eos=False)


@pytest.mark.parametrize("serializer", ["pickle", "cloudpickle"])
def test_pickle_round_trip_keeps_the_class(tokenizer, serializer):
    module = pickle if serializer == "pickle" else pytest.importorskip("cloudpickle")
    restored = module.loads(module.dumps(tokenizer))
    assert type(restored) is MistralTokenizer
    assert type(restored.tokenizer) is type(tokenizer.tokenizer)
    ids = tokenizer.encode(PROMPT)
    assert ids[0] == tokenizer.bos_token_id
    assert restored.encode(PROMPT) == restored.encode(PROMPT, add_special_tokens=True) == ids
    assert restored.decode(ids, skip_special_tokens=True) == PROMPT
    assert restored.vocab_size == tokenizer.vocab_size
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


def _reference_v15_tokens(v15_tokenizer, messages, *, tools=None, chat_template_kwargs=None):
    """Unmodified upstream mistral-common reference encoding for a text chat."""
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    requested = chat_template_kwargs or {}
    request = ChatCompletionRequest.from_openai(
        messages=messages,
        tools=tools,
        continue_final_message=bool(requested.get("continue_final_message", False)),
        reasoning_effort=requested.get("reasoning_effort"),
    )
    return v15_tokenizer.mistral.encode_chat_completion(request).tokens


@pytest.mark.parametrize("cache_chat_segments", [False, True])
def test_fast_encode_chat_v15_matches_mistral_common(
    v15_tokenizer, cache_chat_segments, monkeypatch
):
    """Fast v15 per-message cache and Tekken offset path match mistral-common bit-for-bit."""
    assert v15_tokenizer.version == 15
    assert v15_tokenizer._render_ids_only is True

    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "256")
    v15_tokenizer.cache_chat_segments = cache_chat_segments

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

    ref = _reference_v15_tokens(
        v15_tokenizer,
        messages,
        tools=tools,
        chat_template_kwargs={"reasoning_effort": "high"},
    )

    # _chat_encoder direct path (fast per-message cache disabled) matches upstream bit-for-bit.
    monkeypatch.setattr(v15_tokenizer, "_fast_render_chat", False)
    assert (
        v15_tokenizer.render_chat(
            messages, tools=tools, chat_template_kwargs={"reasoning_effort": "high"}
        )
        == ref
    )
    # Repeat when segment caching is enabled to exercise both cold fill and warm segment hit.
    assert (
        v15_tokenizer.render_chat(
            messages, tools=tools, chat_template_kwargs={"reasoning_effort": "high"}
        )
        == ref
    )

    # Fast per-message cache path: cold fill + warm hit + returned-list mutation immunity.
    monkeypatch.setattr(v15_tokenizer, "_fast_render_chat", True)
    cold = v15_tokenizer.render_chat(
        messages, tools=tools, chat_template_kwargs={"reasoning_effort": "high"}
    )
    assert cold == ref
    assert len(v15_tokenizer._msg_token_cache) == len(messages)
    assert all(isinstance(v, tuple) for v in v15_tokenizer._msg_token_cache.values())

    cold.append(-999)
    warm = v15_tokenizer.render_chat(
        messages, tools=tools, chat_template_kwargs={"reasoning_effort": "high"}
    )
    assert warm == ref
    assert warm is not cold


def test_fast_encode_chat_v15_cache_key_isolation(v15_tokenizer):
    """Per-message cache isolates tools, ModelSettings, tool_call_id, ThinkChunk, prefix, system."""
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

    # 1. Differing tools on identical user prompt.
    base_user = [{"role": "user", "content": "Call a tool."}]
    tool_a = [
        {
            "type": "function",
            "function": {"name": "alpha", "parameters": {"type": "object", "properties": {}}},
        }
    ]
    tool_b = [
        {
            "type": "function",
            "function": {"name": "beta", "parameters": {"type": "object", "properties": {}}},
        }
    ]
    toks_no_tools = v15_tokenizer.render_chat(base_user)
    toks_tool_a = v15_tokenizer.render_chat(base_user, tools=tool_a)
    toks_tool_b = v15_tokenizer.render_chat(base_user, tools=tool_b)
    assert toks_no_tools == _reference_v15_tokens(v15_tokenizer, base_user)
    assert toks_tool_a == _reference_v15_tokens(v15_tokenizer, base_user, tools=tool_a)
    assert toks_tool_b == _reference_v15_tokens(v15_tokenizer, base_user, tools=tool_b)
    assert len({tuple(toks_no_tools), tuple(toks_tool_a), tuple(toks_tool_b)}) == 3

    # 2. Differing ModelSettings (reasoning_effort none vs high vs unset).
    toks_effort_none = v15_tokenizer.render_chat(
        base_user, chat_template_kwargs={"reasoning_effort": "none"}
    )
    toks_effort_high = v15_tokenizer.render_chat(
        base_user, chat_template_kwargs={"reasoning_effort": "high"}
    )
    assert toks_effort_none == _reference_v15_tokens(
        v15_tokenizer, base_user, chat_template_kwargs={"reasoning_effort": "none"}
    )
    assert toks_effort_high == _reference_v15_tokens(
        v15_tokenizer, base_user, chat_template_kwargs={"reasoning_effort": "high"}
    )
    assert toks_effort_none != toks_effort_high
    assert toks_effort_high != toks_no_tools

    # 3. Differing tool_call_id creates distinct tool cache entries.
    v15_tokenizer._msg_token_cache.clear()
    v15_tokenizer._msg_token_cache_tokens = 0
    for call_id in ("call_aaaa", "call_bbbb"):
        msgs = [
            {"role": "user", "content": "Run lookup"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "alpha", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "name": "alpha", "content": "ok"},
        ]
        assert v15_tokenizer.render_chat(msgs, tools=tool_a) == _reference_v15_tokens(
            v15_tokenizer, msgs, tools=tool_a
        )
    tool_keys = [k for k in v15_tokenizer._msg_token_cache if k[0] == "t"]
    assert len(tool_keys) == 2
    assert {k[1] for k in tool_keys} == {"call_aaaa", "call_bbbb"}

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
    toks_open = v15_tokenizer._fast_encode_chat_v15(req_open)
    toks_closed = v15_tokenizer._fast_encode_chat_v15(req_closed)
    assert toks_open == v15_tokenizer.mistral.encode_chat_completion(req_open).tokens
    assert toks_closed == v15_tokenizer.mistral.encode_chat_completion(req_closed).tokens
    assert toks_open != toks_closed

    # 5. AssistantMessage(prefix=True) vs AssistantMessage(prefix=False) with identical text.
    prefix_msgs = [
        {"role": "user", "content": "Say hello"},
        {"role": "assistant", "content": "Hello"},
    ]
    toks_prefix = v15_tokenizer.render_chat(
        prefix_msgs,
        add_generation_prompt=False,
        chat_template_kwargs={"continue_final_message": True},
    )
    toks_non_prefix = v15_tokenizer.render_chat(
        [*prefix_msgs, {"role": "user", "content": "Continue"}],
        add_generation_prompt=True,
    )
    assert toks_prefix == _reference_v15_tokens(
        v15_tokenizer,
        prefix_msgs,
        chat_template_kwargs={"continue_final_message": True},
    )
    assert toks_non_prefix == _reference_v15_tokens(
        v15_tokenizer, [*prefix_msgs, {"role": "user", "content": "Continue"}]
    )
    assert toks_prefix[-1] != v15_tokenizer.eos_token_id
    # Re-sending a cached prefix=True assistant message in non-final position still fails.
    invalid_prefix_req = ChatCompletionRequest(
        messages=[
            UserMessage(content="Say hello"),
            AssistantMessage(content="Hello", prefix=True),
            UserMessage(content="Trailing user"),
        ]
    )
    with pytest.raises(InvalidAssistantMessageException):
        v15_tokenizer._fast_encode_chat_v15(invalid_prefix_req)
    with pytest.raises(InvalidAssistantMessageException):
        v15_tokenizer.mistral.encode_chat_completion(invalid_prefix_req)

    # 6. Distinct SystemMessages do not collide; ThinkChunk in SystemMessage is still rejected.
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
    assert toks_sys_a == _reference_v15_tokens(v15_tokenizer, sys_a)
    assert toks_sys_b == _reference_v15_tokens(v15_tokenizer, sys_b)
    assert toks_sys_a != toks_sys_b

    bad_sys_req = ChatCompletionRequest(
        messages=[
            SystemMessage(content=[ThinkChunk(thinking="secret"), TextChunk(text="rule")]),
            UserMessage(content="Hi"),
        ]
    )
    with pytest.raises(InvalidSystemPromptException):
        v15_tokenizer._fast_encode_chat_v15(bad_sys_req)
    with pytest.raises(InvalidSystemPromptException):
        v15_tokenizer.mistral.encode_chat_completion(bad_sys_req)


def test_fast_encode_chat_v15_settings_digest_preserves_nested_key_order():
    """Settings digest sorts only top-level setting names so nested JSON schema order is kept."""
    from types import SimpleNamespace

    class _FakeSettings:
        def __init__(self, payload):
            self._payload = payload

        def model_dump(self, *, mode="json", exclude_none=True):
            del mode, exclude_none
            return self._payload

    req_ab = SimpleNamespace(
        available_tools=None,
        settings=_FakeSettings(
            {
                "response_format": {"type": "json_schema", "schema": {"a": 1, "b": 2}},
                "reasoning_effort": "high",
            }
        ),
    )
    req_ba = SimpleNamespace(
        available_tools=None,
        settings=_FakeSettings(
            {
                "reasoning_effort": "high",
                "response_format": {"type": "json_schema", "schema": {"b": 2, "a": 1}},
            }
        ),
    )
    req_top_reordered = SimpleNamespace(
        available_tools=None,
        settings=_FakeSettings(
            {
                "reasoning_effort": "high",
                "response_format": {"type": "json_schema", "schema": {"a": 1, "b": 2}},
            }
        ),
    )
    d_ab = mistral_tokenizer_mod._tools_settings_digest(req_ab)
    d_ba = mistral_tokenizer_mod._tools_settings_digest(req_ba)
    d_top = mistral_tokenizer_mod._tools_settings_digest(req_top_reordered)
    assert d_ab == d_top
    assert d_ab != d_ba


def test_fast_encode_chat_v15_multiturn_position_key_isolation(v15_tokenizer):
    """Moving ThinkChunk assistant, tool, and user messages across last_user_idx never serves stale cache."""
    from mistral_common.protocol.instruct.chunk import ThinkChunk
    from mistral_common.protocol.instruct.messages import AssistantMessage, ToolMessage, UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.protocol.instruct.tool_calls import FunctionCall, ToolCall

    gm = v15_tokenizer._chat_encoder
    it = gm.instruct_tokenizer
    orig_encode_user = it.encode_user_message
    orig_encode_tool = it.encode_tool_message
    orig_encode_assistant = it.encode_assistant_message

    calls = {"user": [], "tool": [], "assistant": []}

    def encode_user_message(
        message,
        available_tools,
        is_last,
        is_first,
        system_prompt=None,
        force_img_first=False,
        settings=None,
    ):
        calls["user"].append((message.content, is_first, is_last))
        toks, imgs, auds = orig_encode_user(
            message,
            available_tools,
            is_last,
            is_first,
            system_prompt=system_prompt,
            force_img_first=force_img_first,
            settings=settings,
        )
        # Emit a distinct marker when is_last changes to verify user key includes is_last.
        return ([*toks, 999001 if is_last else 999002], imgs, auds)

    def encode_tool_message(message, is_before_last_user_message):
        calls["tool"].append((message.tool_call_id, is_before_last_user_message))
        toks, imgs, auds = orig_encode_tool(message, is_before_last_user_message)
        return ([*toks, 999011 if is_before_last_user_message else 999012], imgs, auds)

    def encode_assistant_message(message, is_before_last_user_message):
        calls["assistant"].append(is_before_last_user_message)
        if is_before_last_user_message and isinstance(message.content, list):
            # Simulate stripping ThinkChunks for assistant messages before the last user turn.
            stripped = AssistantMessage(
                content=[c for c in message.content if not isinstance(c, ThinkChunk)] or None,
                tool_calls=message.tool_calls,
                prefix=message.prefix,
            )
            return orig_encode_assistant(
                message=stripped, is_before_last_user_message=is_before_last_user_message
            )
        return orig_encode_assistant(
            message=message, is_before_last_user_message=is_before_last_user_message
        )

    it.encode_user_message = encode_user_message
    it.encode_tool_message = encode_tool_message
    it.encode_assistant_message = encode_assistant_message

    user1 = UserMessage(content="Find item 42.")
    asst_think_tc = AssistantMessage(
        content=[ThinkChunk(thinking="Let me look up item 42.", closed=True)],
        tool_calls=[
            ToolCall(
                id="call_42",
                function=FunctionCall(name="lookup", arguments='{"id": 42}'),
            )
        ],
    )
    tool1 = ToolMessage(tool_call_id="call_42", name="lookup", content='{"found": true}')
    user2 = UserMessage(content="Now summarize it.")
    asst2 = AssistantMessage(content="Item 42 was found.")
    user3 = UserMessage(content="Thanks!")

    # Turn 1: user1 is last (is_last=True); asst_think_tc & tool1 are AFTER last_user_idx (False).
    turn1 = ChatCompletionRequest(messages=[user1, asst_think_tc, tool1])
    fast_t1 = v15_tokenizer._fast_encode_chat_v15(turn1)
    ref_t1 = gm.encode_chat_completion(turn1).tokens
    assert fast_t1 == ref_t1
    assert it.BEGIN_THINK in fast_t1

    # Turn 2: user2 becomes last_user_idx; user1 moves to is_last=False, while
    # asst_think_tc and tool1 move from msg_idx > last_user_idx to msg_idx < last_user_idx!
    calls["user"].clear()
    calls["tool"].clear()
    calls["assistant"].clear()
    turn2 = ChatCompletionRequest(messages=[user1, asst_think_tc, tool1, user2])
    fast_t2 = v15_tokenizer._fast_encode_chat_v15(turn2)
    assert calls["user"] == [("Find item 42.", True, False), ("Now summarize it.", False, True)]
    assert calls["tool"] == [("call_42", True)]
    assert calls["assistant"] == [True]
    ref_t2 = gm.encode_chat_completion(turn2).tokens
    assert fast_t2 == ref_t2
    # ThinkChunk was stripped in turn 2 because asst_think_tc moved before last_user_idx.
    assert it.BEGIN_THINK not in fast_t2

    # Turn 3: user1, asst_think_tc, and tool1 retain their historical positions and hit the cache.
    calls["user"].clear()
    calls["tool"].clear()
    calls["assistant"].clear()
    turn3 = ChatCompletionRequest(messages=[user1, asst_think_tc, tool1, user2, asst2, user3])
    fast_t3 = v15_tokenizer._fast_encode_chat_v15(turn3)
    assert calls["user"] == [("Now summarize it.", False, False), ("Thanks!", False, True)]
    assert calls["tool"] == []
    assert calls["assistant"] == [True]  # only asst2 encoded; asst_think_tc hit cache
    ref_t3 = gm.encode_chat_completion(turn3).tokens
    assert fast_t3 == ref_t3


def test_fast_encode_chat_v15_version_and_signature_gating(
    v15_tekken_path, v15_tokenizer, monkeypatch
):
    """Fast path cleanly falls back on unsupported mistral-common versions or changed signatures."""
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    # 1. Unsupported package versions (e.g. 2.0.0rc1 or 1.11.2) disable both fast paths cleanly.
    for bad_ver in ("2.0.0rc1", "2.0.0", "1.11.2"):
        monkeypatch.setattr(mistral_tokenizer_mod, "package_version", lambda _pkg: bad_ver)
        gated = MistralTokenizer.from_pretrained(str(v15_tekken_path))
        assert gated._render_ids_only is False
        req = ChatCompletionRequest(messages=[UserMessage(content="Hello")])
        assert gated._fast_encode_chat_v15(req) is None
        assert gated.render_chat([{"role": "user", "content": "Hello"}]) == _reference_v15_tokens(
            gated, [{"role": "user", "content": "Hello"}]
        )

    # 2. Required keyword-only arg added to an encoder method (e.g. media_encoding_policy in v2)
    # causes signature check to return False and fall back instead of raising TypeError.
    monkeypatch.undo()
    it = v15_tokenizer._chat_encoder.instruct_tokenizer
    orig_encode_tool = it.encode_tool_message

    def encode_tool_v2_sig(message, is_before_last_user_message, *, media_encoding_policy):
        del media_encoding_policy
        return orig_encode_tool(message, is_before_last_user_message)

    it.encode_tool_message = encode_tool_v2_sig
    req = ChatCompletionRequest(messages=[UserMessage(content="Hello")])
    assert v15_tokenizer._fast_encode_chat_v15(req) is None


def test_fast_encode_chat_v15_cache_eviction_and_accounting(v15_tokenizer, monkeypatch):
    """Per-message cache enforces entry/token limits, rejects oversized entries, and keeps accounting exact."""

    def _assert_accounting():
        assert v15_tokenizer._msg_token_cache_tokens == sum(
            len(v) for v in v15_tokenizer._msg_token_cache.values()
        )

    m1 = [{"role": "user", "content": "alpha one"}]
    m2 = [{"role": "user", "content": "beta two"}]
    m3 = [{"role": "user", "content": "gamma three"}]

    # 1. Entry-limit LRU eviction: promote m1 before inserting m3 so m2 is evicted.
    monkeypatch.setattr(mistral_tokenizer_mod, "_MSG_TOKEN_CACHE_MAX_ENTRIES", 2)
    monkeypatch.setattr(mistral_tokenizer_mod, "_MSG_TOKEN_CACHE_MAX_TOKENS", 10_000)
    t1 = v15_tokenizer.render_chat(m1)
    k1 = next(iter(v15_tokenizer._msg_token_cache))
    t2 = v15_tokenizer.render_chat(m2)
    k2 = [k for k in v15_tokenizer._msg_token_cache if k != k1][0]
    assert v15_tokenizer.render_chat(m1) == t1  # promote m1 to MRU
    t3 = v15_tokenizer.render_chat(m3)
    assert len(v15_tokenizer._msg_token_cache) == 2
    assert k1 in v15_tokenizer._msg_token_cache and k2 not in v15_tokenizer._msg_token_cache
    _assert_accounting()
    assert v15_tokenizer.render_chat(m2) == _reference_v15_tokens(v15_tokenizer, m2) == t2
    _assert_accounting()

    # 2. Token-limit eviction: budget fits one message (minus BOS) but not two.
    v15_tokenizer._msg_token_cache.clear()
    v15_tokenizer._msg_token_cache_tokens = 0
    msg_tok_len = len(t1) - 1
    monkeypatch.setattr(mistral_tokenizer_mod, "_MSG_TOKEN_CACHE_MAX_ENTRIES", 100)
    monkeypatch.setattr(mistral_tokenizer_mod, "_MSG_TOKEN_CACHE_MAX_TOKENS", msg_tok_len + 1)
    assert v15_tokenizer.render_chat(m1) == t1
    assert v15_tokenizer.render_chat(m3) == t3
    assert len(v15_tokenizer._msg_token_cache) == 1
    assert k1 not in v15_tokenizer._msg_token_cache
    assert v15_tokenizer._msg_token_cache_tokens <= msg_tok_len + 1
    _assert_accounting()
    assert v15_tokenizer.render_chat(m1) == _reference_v15_tokens(v15_tokenizer, m1)
    _assert_accounting()

    # 3. Oversized single message is not cached and does not evict existing entries.
    before_keys = list(v15_tokenizer._msg_token_cache)
    before_tokens = v15_tokenizer._msg_token_cache_tokens
    m_big = [{"role": "user", "content": "oversized payload " * 20}]
    assert v15_tokenizer.render_chat(m_big) == _reference_v15_tokens(v15_tokenizer, m_big)
    assert list(v15_tokenizer._msg_token_cache) == before_keys
    assert v15_tokenizer._msg_token_cache_tokens == before_tokens
    _assert_accounting()


def test_chat_tekken_handles_long_text_and_surrogates(v15_tokenizer):
    """_chat_tekken matches Tekkenizer.encode bit-for-bit and _TekkenSegments enforces LRU limits."""
    from types import SimpleNamespace

    import numpy as np

    raw = v15_tokenizer.tokenizer
    wrapped = mistral_tokenizer_mod._chat_tekken(raw, cache_segments=True)
    long_text = "Tekken NumPy offset verification 巴黎 🙂 " * 20
    assert len(long_text) >= 256
    assert wrapped.encode(long_text, bos=False, eos=False) == raw.encode(
        long_text, bos=False, eos=False
    )
    surrogate_text = ("abc " * 80) + "\ud800"
    assert wrapped.encode(surrogate_text, bos=False, eos=False) == raw.encode(
        surrogate_text, bos=False, eos=False
    )

    # Entry-limit LRU eviction: accessing the older entry keeps it over the newer untouched one.
    entry_cache = mistral_tokenizer_mod._TekkenSegments(
        SimpleNamespace(min_chars=1, max_entries=2, max_total_chars=100)
    )
    entry_cache.put("aaa", np.array([1, 2]))
    entry_cache.put("bbb", np.array([3, 4]))
    cached_a = entry_cache.get("aaa")
    assert cached_a is not None and not cached_a.flags.writeable
    entry_cache.put("ccc", np.array([5, 6]))
    assert list(entry_cache._entries) == ["aaa", "ccc"]
    assert entry_cache.get("bbb") is None
    assert entry_cache._chars == 6

    # Character-limit LRU eviction independent of entry limit.
    char_cache = mistral_tokenizer_mod._TekkenSegments(
        SimpleNamespace(min_chars=1, max_entries=10, max_total_chars=6)
    )
    char_cache.put("aaaa", np.array([1]))
    char_cache.put("bb", np.array([2]))
    assert char_cache.get("aaaa") is not None
    char_cache.put("cc", np.array([3]))
    assert list(char_cache._entries) == ["aaaa", "cc"]
    assert char_cache.get("bb") is None
    assert char_cache._chars == 6
