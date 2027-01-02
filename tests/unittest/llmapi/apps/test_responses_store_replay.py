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
"""Offline tests for Responses storage and replay, and the endpoint up to preprocessing."""

import asyncio
import json
import pickle
from types import SimpleNamespace
from typing import Callable
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi.testclient import TestClient
from openai.types.responses import ResponseFunctionToolCall
from test_common.serve.app_factory import AggConfig, isolated_serve_env
from test_common.serve.fakes import FakeLLM, ScriptedOutput, ScriptedStep

from tensorrt_llm.executor import RequestError
from tensorrt_llm.serve.openai_protocol import DisaggregatedParams, ResponsesRequest
from tensorrt_llm.serve.responses_utils import (
    ConversationHistoryStore,
    ResponsesStreamingProcessor,
    _create_input_messages,
    _create_output_messages,
    request_preprocess,
)
from tensorrt_llm.serve.serving_extensions import ServingExtension

pytestmark = pytest.mark.cpu_only


def _call(call_id="call_1", name="exec", arguments='{"cmd": "ls"}'):
    return ResponseFunctionToolCall(
        type="function_call",
        id=f"fc_{call_id}",
        call_id=call_id,
        name=name,
        arguments=arguments,
        status="completed",
    )


def _tool_result_item(call_id="call_1", output="ok"):
    return {"type": "function_call_output", "call_id": call_id, "output": output}


def _contents(text=None, reasoning=None, calls=()):
    return {
        "text_content": text,
        "reasoning_content": reasoning,
        "tool_calls": list(calls),
    }


# ---------------------------------------------------------------------------
# The store writer: a tool-call-bearing turn is an assistant turn
# ---------------------------------------------------------------------------

_STORED_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "exec", "arguments": '{"cmd": "ls"}'},
}


@pytest.mark.parametrize(
    "contents, expected",
    [
        (
            _contents(calls=[_call()]),
            [{"role": "assistant", "content": None, "tool_calls": [_STORED_CALL]}],
        ),
        (
            _contents(text="Running it.", calls=[_call()]),
            [{"role": "assistant", "content": "Running it.", "tool_calls": [_STORED_CALL]}],
        ),
        (_contents(text="Hello."), [{"role": "assistant", "content": "Hello."}]),
    ],
    ids=["calls_only", "text_and_calls", "text_only"],
)
def test_a_turn_is_stored_with_its_calls(contents, expected):
    assert _create_output_messages(contents) == expected


def test_a_reasoning_turn_carries_reasoning_and_calls():
    (message,) = _create_output_messages(_contents(reasoning="think", calls=[_call()]))
    assert message["reasoning"] == "think"
    assert message["tool_calls"] == [_STORED_CALL]


# ---------------------------------------------------------------------------
# Replay: strip the reasoning, keep the calls
# ---------------------------------------------------------------------------


def _replay(prev_msgs, request_input="hi", **request_overrides):
    request = ResponsesRequest(model="m", input=request_input, **request_overrides)
    return asyncio.run(_create_input_messages(request=request, prev_msgs=prev_msgs))


def test_replaying_a_reasoning_call_turn_preserves_the_calls():
    stored = _create_output_messages(_contents(reasoning="think", calls=[_call()]))
    replayed = _replay(stored)
    assert all("reasoning" not in m for m in replayed)
    carried = [m for m in replayed if m.get("tool_calls")]
    assert carried and carried[0]["tool_calls"][0]["id"] == "call_1"


def test_replay_drops_a_reasoning_only_turn_and_keeps_others_as_stored():
    plain = {"role": "assistant", "content": None, "tool_calls": [_STORED_CALL]}
    replayed = _replay(_create_output_messages(_contents(reasoning="think")) + [plain])
    assert replayed[0] is plain
    assert replayed[1:] == [{"role": "user", "content": "hi"}]


@pytest.mark.asyncio
async def test_a_reused_response_id_keeps_only_its_latest_history() -> None:
    """A client-set request_id stored again replaces its history and is evicted last."""
    store = ConversationHistoryStore(resp_capacity=2, max_conversations=4)

    async def turn(resp_id: str, text: str) -> None:
        await store.store_messages(resp_id, [{"role": "user", "content": text}], None)
        answer = {"role": "assistant", "content": f"answer {text}"}
        await store.store_response(resp=SimpleNamespace(id=resp_id, text=text), resp_msgs=[answer])

    for resp_id, text in (
        ("resp_retry", "0"),
        ("resp_a", "a"),
        ("resp_retry", "1"),
        ("resp_b", "b"),
    ):
        await turn(resp_id, text)
    assert await store.load_response("resp_a") is None
    assert (await store.load_response("resp_retry")).text == "1"
    assert await store.get_conversation_history("resp_retry") == [
        {"role": "user", "content": "1"},
        {"role": "assistant", "content": "answer 1"},
    ]
    assert list(store.conversation_to_response.values()).count("resp_retry") == 1


def test_trimming_a_stored_conversation_leaves_the_callers_messages_whole():
    store = ConversationHistoryStore(resp_capacity=1)
    messages = [{"role": ("user", "assistant")[i % 2], "content": str(i)} for i in range(8)]
    original = list(messages)
    asyncio.run(store.store_messages("resp_1", messages, None))
    assert messages == original
    assert store.conversations[store.response_to_conversation["resp_1"]] == original[4:]


# ---------------------------------------------------------------------------
# The full chain: write -> store -> read via previous_response_id -> tool result
# ---------------------------------------------------------------------------


async def _chain(output_contents, call_id):
    store = ConversationHistoryStore()
    first = ResponsesRequest(model="m", input="do the thing", request_id="resp_first")
    input_msgs = await _create_input_messages(request=first, prev_msgs=[])
    await store.store_messages("resp_first", input_msgs, None)

    output_msgs = _create_output_messages(output_contents)
    await store.store_response(
        resp=SimpleNamespace(id="resp_first"), resp_msgs=output_msgs, prev_resp_id=None
    )

    prev_msgs = await store.get_conversation_history("resp_first")
    follow_up = ResponsesRequest(
        model="m",
        input=[_tool_result_item(call_id=call_id)],
        previous_response_id="resp_first",
        store=False,
        request_id="resp_second",
    )
    return await _create_input_messages(request=follow_up, prev_msgs=prev_msgs)


@pytest.mark.parametrize(
    "contents,call_id",
    [
        (_contents(calls=[_call()]), "call_1"),
        (_contents(reasoning="let me think", calls=[_call(call_id="call_2")]), "call_2"),
    ],
    ids=["tool-only-turn", "reasoning-plus-call-turn"],
)
def test_the_stored_call_precedes_its_result_on_replay(contents, call_id):
    messages = asyncio.run(_chain(contents, call_id))
    call_pos = [
        i
        for i, m in enumerate(messages)
        if any(c.get("id") == call_id for c in (m.get("tool_calls") or []))
    ]
    result_pos = [
        i
        for i, m in enumerate(messages)
        if m.get("role") == "tool" and m.get("tool_call_id") == call_id
    ]
    assert call_pos and result_pos, f"orphaned result: {messages}"
    assert call_pos[0] < result_pos[0]
    assert all("reasoning" not in m for m in messages)


# ---------------------------------------------------------------------------
# The two store switches are independent
# ---------------------------------------------------------------------------


def _fake_rendering(
    monkeypatch: pytest.MonkeyPatch, on_render: Callable[[list[dict]], None]
) -> None:
    """Fake the rendering request_preprocess runs; each render gives tokens [9].

    ``on_render`` receives the chat messages of every rendered turn.
    """
    import tensorrt_llm.serve.responses_utils as ru

    def fake_parse(messages, model_config, multimodal_server_config=None, *, processor=None):
        on_render(list(messages))

        async def mm():
            return None, None

        return list(messages), mm(), {}, None

    async def fake_render(resources, mm_coroutines, **kwargs):
        return SimpleNamespace(token_ids=[9], text=None), await mm_coroutines

    resources = SimpleNamespace(extension=ServingExtension())
    monkeypatch.setattr(ru, "parse_chat_messages_coroutines", fake_parse)
    monkeypatch.setattr(ru, "RenderResources", SimpleNamespace(from_parts=lambda **kw: resources))
    monkeypatch.setattr(ru, "render_conversation_with_media", fake_render)
    monkeypatch.setattr(ru, "resolve_top_level_model_type", lambda cfg: "llama")
    monkeypatch.setattr(ru, "add_thinking_budget_logits_processor", lambda *a, **k: None)
    monkeypatch.setattr(
        ResponsesRequest, "to_sampling_params", lambda self, **kw: SimpleNamespace()
    )


async def _preprocess(
    monkeypatch: pytest.MonkeyPatch,
    store_flag: bool,
    relayed: bool,
    server_store: bool = True,
    first_turn: bool = False,
) -> tuple[bool, bool]:
    """Run the real request_preprocess with rendering faked; the store is real.

    A relayed turn is a generation-only request carrying the context worker's
    prompt tokens, so nothing is rendered. A first turn continues no response.
    """
    import tensorrt_llm.serve.responses_utils as ru

    store = ConversationHistoryStore()
    await store.store_messages(
        "resp_prev",
        [
            {"role": "user", "content": "earlier turn"},
            {"role": "assistant", "content": "earlier answer"},
        ],
        None,
    )

    captured = {}

    def on_render(messages: list[dict]) -> None:
        # A relayed turn never renders.
        assert not relayed, "a relayed turn rendered"
        captured["messages"] = messages

    _fake_rendering(monkeypatch, on_render)

    earlier = [
        {"role": "user", "content": "earlier turn"},
        {"role": "assistant", "content": "earlier answer"},
    ]
    continues = server_store and not first_turn
    prior = earlier if continues else []
    # Two turns branch from resp_prev and overlap: both are preprocessed
    # before either completes.
    requests = []
    saw_prior = False
    for request_id, text in (("resp_new", "next turn"), ("resp_other", "other turn")):
        relay = (
            dict(
                disaggregated_params=DisaggregatedParams(request_type="generation_only"),
                prompt_token_ids=[1, 2, 3],
            )
            if relayed
            else {}
        )
        request = ResponsesRequest(
            model="m",
            input=text,
            instructions="be brief",
            # A server with storage disabled refuses previous_response_id.
            previous_response_id="resp_prev" if continues else None,
            store=store_flag,
            request_id=request_id,
            **relay,
        )
        tokens, _ = await request_preprocess(
            request=request,
            prev_response=None,
            conversation_store=store,
            enable_store=server_store,
            use_harmony=False,
            tokenizer=None,
            model_config=None,
            processor=None,
            reasoning_parser=None,
        )
        # A relayed turn runs the relayed prompt; the renderer gives [9].
        assert tokens == ([1, 2, 3] if relayed else [9])
        captures = store_flag and server_store
        assert (request._messages_to_store is not None) == captures
        if captures and relayed:
            # A relayed turn renders nothing but keeps its input, as a
            # rendered turn does, and not its instructions.
            assert request._messages_to_store == [
                *prior,
                {"role": "user", "content": text},
            ]
            # A copy: later changes to resp_prev's history leave the turn's alone.
            assert request._messages_to_store is not await store.get_conversation_history(
                "resp_prev"
            )
        if request_id == "resp_new" and not relayed:
            saw_prior = any(m.get("content") == "earlier answer" for m in captured["messages"])
        requests.append(request)
    # Preprocessing stores nothing, so a request refused after it leaves the
    # previous conversation as it was.
    assert "resp_new" not in store.response_to_conversation
    assert await store.get_conversation_history("resp_prev") == earlier

    def answer(request: ResponsesRequest) -> dict[str, str]:
        return {"role": "assistant", "content": f"answer to {request.input}"}

    monkeypatch.setattr(
        ru,
        "_create_response",
        lambda **kw: (
            SimpleNamespace(id=kw["request"].request_id, status="completed"),
            [answer(kw["request"])],
        ),
    )

    async def generation_fails() -> None:
        raise RuntimeError("generation failed")

    async def generation_finishes() -> object:
        return object()

    # A turn whose generation fails stores nothing.
    with pytest.raises(RuntimeError, match="generation failed"):
        await ru.create_response(
            request=requests[0],
            sampling_params=None,
            model_name="m",
            conversation_store=store,
            generator=generation_fails(),
            enable_store=server_store,
            use_harmony=False,
        )
    assert "resp_new" not in store.response_to_conversation
    # The later-preprocessed turn completes first.
    for request in reversed(requests):
        await ru.create_response(
            request=request,
            sampling_params=None,
            model_name="m",
            conversation_store=store,
            generator=generation_finishes(),
            enable_store=server_store,
            use_harmony=False,
        )
    persisted = "resp_new" in store.response_to_conversation
    if persisted:
        # Each turn has its own history, without its instructions; neither
        # changes resp_prev's or the other's.
        for request in requests:
            assert await store.get_conversation_history(request.request_id) == [
                *prior,
                {"role": "user", "content": request.input},
                answer(request),
            ]
        assert await store.get_conversation_history("resp_prev") == earlier
    return saw_prior, persisted


@pytest.mark.parametrize(
    "store_flag,relayed,server_store,first_turn",
    [
        (False, False, True, False),
        (True, False, True, False),
        (False, True, True, False),
        (True, True, True, False),
        (True, True, True, True),
        (True, False, False, False),
        (True, True, False, False),
    ],
    ids=[
        "off",
        "on",
        "relayed-off",
        "relayed",
        "relayed-first-turn",
        "server-off",
        "relayed-server-off",
    ],
)
def test_prior_context_is_read_whether_or_not_the_turn_is_stored(
    monkeypatch: pytest.MonkeyPatch,
    store_flag: bool,
    relayed: bool,
    server_store: bool,
    first_turn: bool,
) -> None:
    """The turn is stored, input and output together, once generation returns.

    A server with storage disabled neither reads nor stores any history.
    """
    saw_prior, persisted = asyncio.run(
        _preprocess(
            monkeypatch,
            store_flag=store_flag,
            relayed=relayed,
            server_store=server_store,
            first_turn=first_turn,
        )
    )
    # A relayed turn reads its prior history but renders nothing.
    assert saw_prior == (server_store and not relayed)
    assert persisted == (store_flag and server_store)


@pytest.mark.parametrize(
    "relayed,server_store,store,first_turn",
    [
        (False, True, True, False),
        (True, True, True, False),
        (True, True, True, True),
        (False, True, False, False),
        (True, True, False, False),
        (False, False, True, False),
        (True, False, True, False),
    ],
    ids=[
        "rendered",
        "relayed",
        "relayed-first-turn",
        "rendered-off",
        "relayed-off",
        "rendered-server-off",
        "relayed-server-off",
    ],
)
def test_a_stored_harmony_turn_keeps_its_history_without_reasoning(
    monkeypatch: pytest.MonkeyPatch,
    relayed: bool,
    server_store: bool,
    store: bool,
    first_turn: bool,
) -> None:
    """A stored Harmony turn captures its history and input minus analysis messages.

    A generation-only worker runs the relayed prompt tokens and captures the
    same history a rendered turn does; a request or server with storage
    disabled captures none.
    """
    from openai_harmony import Message, Role

    import tensorrt_llm.serve.responses_utils as ru

    rendered: list[Message] = []

    def render(messages: list[Message]) -> list[int]:
        # A relayed turn never renders.
        assert not relayed, "a relayed turn rendered"
        rendered.extend(messages)
        return [9, 9, 9]

    monkeypatch.setattr(ru, "_render_for_completion", render)
    earlier = [
        Message.from_role_and_content(Role.USER, "earlier turn"),
        Message.from_role_and_content(Role.ASSISTANT, "thinking").with_channel("analysis"),
        Message.from_role_and_content(Role.ASSISTANT, "earlier answer").with_channel("final"),
    ]
    continues = server_store and not first_turn
    prev_response = SimpleNamespace(output=[]) if continues else None
    if relayed:
        history_store = ConversationHistoryStore()
        asyncio.run(history_store.store_messages("resp_prev", earlier, None))
        monkeypatch.setattr(
            ru,
            "get_harmony_adapter",
            lambda: SimpleNamespace(get_stop_tokens=lambda: []),
        )
        monkeypatch.setattr(
            ResponsesRequest, "to_sampling_params", lambda self, **kw: SimpleNamespace()
        )
        monkeypatch.setattr(ru, "add_thinking_budget_logits_processor", lambda *a, **k: None)
        request = ResponsesRequest(
            model="m",
            input="next turn",
            instructions="be brief",
            reasoning={"effort": "low"},
            # A server with storage disabled refuses previous_response_id.
            previous_response_id="resp_prev" if continues else None,
            request_id="resp_new",
            store=store,
            disaggregated_params=DisaggregatedParams(request_type="generation_only"),
            prompt_token_ids=[1, 2, 3],
        )
        tokens, _ = asyncio.run(
            request_preprocess(
                request=request,
                prev_response=prev_response,
                conversation_store=history_store,
                enable_store=server_store,
                use_harmony=True,
            )
        )
        if server_store and store:
            # A copy: later changes to resp_prev's history leave the turn's alone.
            assert request._messages_to_store is not asyncio.run(
                history_store.get_conversation_history("resp_prev")
            )
    else:
        request = ResponsesRequest(
            model="m",
            input="next turn",
            instructions="be brief",
            reasoning={"effort": "low"},
            request_id="resp_new",
            store=store,
        )
        tokens = asyncio.run(
            ru._create_input_tokens_harmony(
                request=request,
                # A server with storage disabled has no previous turn.
                prev_response=prev_response,
                prev_msgs=earlier if continues else [],
                conversation_store=None,
                enable_store=server_store,
            )
        )
    # A relayed turn runs the relayed prompt; the renderer gives [9, 9, 9].
    assert tokens == ([1, 2, 3] if relayed else [9, 9, 9])
    stored = server_store and store
    # Both drop analysis messages and add the input; a first turn opens with
    # the system and developer messages.
    opening = (
        [earlier[0], earlier[2]]
        if continues
        else [
            ru._get_system_message(reasoning_effort="low"),
            ru._get_developer_message("be brief", request.tools),
        ]
    )
    history = [*opening, Message.from_role_and_content(Role.USER, "next turn")]
    assert request._messages_to_store == (history if stored else None)
    # Storage drops analysis messages from the stored copy, never from the prompt.
    if continues and not relayed:
        assert earlier[1] in rendered

    # create_response stores the Harmony turn with its answer.
    answer = Message.from_role_and_content(Role.ASSISTANT, "answer").with_channel("final")
    monkeypatch.setattr(
        ru,
        "_create_response",
        lambda **kw: (SimpleNamespace(id="resp_new", status="completed"), [answer]),
    )
    persisted = ConversationHistoryStore()
    asyncio.run(
        ru.create_response(
            request=request,
            sampling_params=None,
            model_name="m",
            conversation_store=persisted,
            generation_result=object(),
            enable_store=server_store,
            use_harmony=True,
        )
    )
    expected = [*history, answer] if stored else []
    assert asyncio.run(persisted.get_conversation_history("resp_new")) == expected


def _server_up_to_preprocess(monkeypatch):
    """An OpenAIServer whose /v1/responses handler stops at preprocessing."""
    import tensorrt_llm.serve.openai_server as server_module
    from tensorrt_llm.serve.openai_server import OpenAIServer

    server = object.__new__(OpenAIServer)
    server.model = "test-model"
    server.enable_store = True
    server.use_harmony = False
    server.tokenizer = None
    server.model_config = None
    server.processor = None
    server.multimodal_server_config = None
    server.chat_template = None
    server.allow_request_chat_template = False
    server.tool_parser = None
    server.metrics_collector = None
    server.generator = SimpleNamespace(
        args=SimpleNamespace(reasoning_parser=None, num_postprocess_workers=0)
    )
    server.conversation_store = ConversationHistoryStore()
    asyncio.run(
        server.conversation_store.store_response(
            resp=SimpleNamespace(id="resp_prev"), resp_msgs=[], prev_resp_id=None
        )
    )

    captured = {}

    async def fake_preprocess(**kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop after the handoff")

    monkeypatch.setattr(server_module, "responses_api_request_preprocess", fake_preprocess)
    raw_request = SimpleNamespace(
        state=SimpleNamespace(),
        headers={},
        url=SimpleNamespace(path="/v1/responses"),
        json=AsyncMock(return_value={}),
    )
    return server, raw_request, captured


def test_the_endpoint_hands_preprocess_the_server_switch(monkeypatch):
    """A store=false request must not flip the flag preprocessing receives."""
    server, raw_request, captured = _server_up_to_preprocess(monkeypatch)
    request = ResponsesRequest(
        model="test-model", input="hi", previous_response_id="resp_prev", store=False
    )
    asyncio.run(server.openai_responses(request, raw_request))

    assert captured.get("enable_store") is True
    assert captured["request"].store is False


def test_protected_disagg_fields_are_checked_before_anything_is_rendered(monkeypatch):
    server, raw_request, captured = _server_up_to_preprocess(monkeypatch)
    server._validate_internal_disagg_request = Mock(side_effect=ValueError("unsigned"))
    request = ResponsesRequest(
        model="test-model",
        input="hi",
        disaggregated_params=DisaggregatedParams(request_type="generation_only"),
    )
    response = asyncio.run(server.openai_responses(request, raw_request))

    assert response.status_code == 400
    assert captured == {}


@pytest.mark.parametrize(
    "fields, warned",
    [({}, False), ({"parallel_tool_calls": True}, False), ({"parallel_tool_calls": False}, True)],
)
def test_unenforced_parallel_tool_calls_is_logged_only_when_requested(monkeypatch, fields, warned):
    server, raw_request, _ = _server_up_to_preprocess(monkeypatch)
    request = ResponsesRequest(model="test-model", input="hi", **fields)
    with patch("tensorrt_llm.serve.openai_server.logger") as mock_logger:
        asyncio.run(server.openai_responses(request, raw_request))
    keys = [c.kwargs.get("key") for c in mock_logger.warning_once.call_args_list]
    assert ("responses_parallel_tool_calls_unenforced" in keys) is warned


# ---------------------------------------------------------------------------
# Instructions apply to their own turn only
# ---------------------------------------------------------------------------


async def _chain_turns(
    monkeypatch: pytest.MonkeyPatch,
    turns: list[dict],
    relay_last: bool = False,
) -> tuple[list[list[dict]], list[dict]]:
    """Run each turn through the real request_preprocess and create_response.

    Rendering is faked to capture the messages each turn renders; the store is
    real. Returns the rendered messages of every rendered turn and the last
    turn's stored history.
    """
    import tensorrt_llm.serve.responses_utils as ru

    rendered = []
    _fake_rendering(monkeypatch, rendered.append)
    monkeypatch.setattr(
        ru,
        "_create_response",
        lambda **kw: (
            SimpleNamespace(id=kw["request"].request_id, status="completed"),
            [
                {
                    "role": "assistant",
                    "content": f"answer {kw['request'].request_id.removeprefix('resp_')}",
                }
            ],
        ),
    )

    async def generation_finishes() -> object:
        return object()

    store = ConversationHistoryStore()
    previous = None
    for i, fields in enumerate(turns):
        relay = (
            dict(
                disaggregated_params=DisaggregatedParams(request_type="generation_only"),
                prompt_token_ids=[1, 2, 3],
            )
            if relay_last and i == len(turns) - 1
            else {}
        )
        request = ResponsesRequest(
            model="m",
            previous_response_id=previous,
            request_id=f"resp_{i}",
            store=True,
            **fields,
            **relay,
        )
        await request_preprocess(
            request=request,
            prev_response=None,
            conversation_store=store,
            enable_store=True,
            use_harmony=False,
            tokenizer=None,
            model_config=None,
            processor=None,
            reasoning_parser=None,
        )
        await ru.create_response(
            request=request,
            sampling_params=None,
            model_name="m",
            conversation_store=store,
            generator=generation_finishes(),
            enable_store=True,
            use_harmony=False,
        )
        previous = request.request_id
    return rendered, await store.get_conversation_history(previous)


def _system(messages: list[dict]) -> list[str]:
    return [m["content"] for m in messages if m["role"] == "system"]


@pytest.mark.parametrize(
    "instructions, expected",
    [
        (
            ["Answer in French.", "Answer in English."],
            [["Answer in French."], ["Answer in English."]],
        ),
        (["Be brief."] * 3, [["Be brief."]] * 3),
        (["Be brief.", None], [["Be brief."], []]),
        (["Be brief.", ""], [["Be brief."], []]),
    ],
    ids=["changed", "repeated", "omitted", "empty"],
)
def test_a_follow_up_renders_only_its_own_instructions(
    monkeypatch: pytest.MonkeyPatch, instructions: list[str | None], expected: list[list[str]]
) -> None:
    """previous_response_id does not carry a turn's instructions over to the next."""
    turns = [dict(input=f"question {i}", instructions=text) for i, text in enumerate(instructions)]
    rendered, stored = asyncio.run(_chain_turns(monkeypatch, turns))
    assert [_system(messages) for messages in rendered] == expected
    # The conversation itself is replayed and stored whole.
    conversation = [text for i in range(len(turns)) for text in (f"question {i}", f"answer {i}")]
    assert [m["content"] for m in rendered[-1] if m["role"] != "system"] == conversation[:-1]
    assert [m["content"] for m in stored] == conversation


@pytest.mark.parametrize("role", ["system", "developer"])
def test_a_system_message_sent_in_input_carries_over(
    monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    turns = [
        dict(
            input=[
                {"type": "message", "role": role, "content": "Speak like a pirate."},
                {"type": "message", "role": "user", "content": "hi"},
            ],
            instructions="Be brief.",
        ),
        dict(input="again", instructions="Be brief."),
    ]
    rendered, _ = asyncio.run(_chain_turns(monkeypatch, turns))
    assert [(m["role"], m["content"]) for m in rendered[1][:2]] == [
        ("system", "Be brief."),
        (role, "Speak like a pirate."),
    ]


@pytest.mark.parametrize("instructions", [None, "Be brief."], ids=["without", "with"])
def test_a_relayed_turn_stores_its_whole_conversation(
    monkeypatch: pytest.MonkeyPatch, instructions: str | None
) -> None:
    turns = [dict(input="first"), dict(input="next", instructions=instructions)]
    _, stored = asyncio.run(_chain_turns(monkeypatch, turns, relay_last=True))
    assert stored == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer 0"},
        {"role": "user", "content": "next"},
        {"role": "assistant", "content": "answer 1"},
    ]


# ---------------------------------------------------------------------------
# Streaming persistence: POST /v1/responses (stream=true) -> GET / continuation
# ---------------------------------------------------------------------------


def _parse_sse_events(body: str) -> list[dict]:
    events = []
    for frame in body.split("\n\n"):
        for line in frame.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: ") :]))
    return events


def test_streamed_response_is_stored_and_can_be_continued(tmp_path) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig())
        assert isinstance(server.generator, FakeLLM)
        server.generator.script(
            ScriptedOutput(
                steps=(
                    ScriptedStep(text="hello", token_ids=(6,)),
                    ScriptedStep(text=" ok", token_ids=(7,), finish_reason="stop"),
                )
            ),
            ScriptedOutput(steps=(ScriptedStep(text="ok", token_ids=(7,), finish_reason="stop"),)),
        )
        client = env.client(server.app)

        first = client.post(
            "/v1/responses",
            json={"model": "fake-model", "input": "hi", "stream": True, "store": True},
        )
        assert first.status_code == 200
        events = _parse_sse_events(first.text)
        emitted_messages = [
            e["item"]
            for e in events
            if e.get("type") == "response.output_item.done"
            and e.get("item", {}).get("type") == "message"
        ]
        assert len(emitted_messages) == 1
        completed = [e for e in events if e.get("type") == "response.completed"]
        assert len(completed) == 1
        terminal_snapshot = completed[0]["response"]
        resp_id = terminal_snapshot["id"]
        terminal_messages = [
            item for item in terminal_snapshot["output"] if item["type"] == "message"
        ]
        assert len(terminal_messages) == 1

        fetched = client.get(f"/v1/responses/{resp_id}")
        assert fetched.status_code == 200, fetched.text
        fetched_body = fetched.json()
        assert fetched_body
        fetched_messages = [item for item in fetched_body["output"] if item["type"] == "message"]
        assert len(fetched_messages) == 1
        for field in ("id", "content"):
            assert (
                emitted_messages[0][field]
                == terminal_messages[0][field]
                == fetched_messages[0][field]
            )

        def _normalize_usage(usage):
            if not isinstance(usage, dict):
                return usage
            normalized = dict(usage)
            details = normalized.get("input_tokens_details")
            if isinstance(details, dict) and details.get("cache_write_tokens_details") is None:
                normalized["input_tokens_details"] = {
                    k: v for k, v in details.items() if k != "cache_write_tokens_details"
                }
            return normalized

        for key, value in fetched_body.items():
            if key == "usage":
                assert _normalize_usage(terminal_snapshot[key]) == _normalize_usage(value), (
                    f"field {key!r} differs"
                )
            else:
                assert terminal_snapshot[key] == value, f"field {key!r} differs"

        follow_up = client.post(
            "/v1/responses",
            json={
                "model": "fake-model",
                "input": "ok",
                "previous_response_id": resp_id,
                "stream": True,
                "store": True,
            },
        )
        assert follow_up.status_code == 200, follow_up.text
        follow_up_events = _parse_sse_events(follow_up.text)
        follow_up_id = [e for e in follow_up_events if e.get("type") == "response.completed"][0][
            "response"
        ]["id"]
        history = asyncio.run(server.conversation_store.get_conversation_history(follow_up_id))
        assert history == [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello ok"},
            {"role": "user", "content": "ok"},
            {"role": "assistant", "content": "ok"},
        ]

        deleted = client.delete(f"/v1/responses/{resp_id}")
        assert deleted.status_code == 200
        assert client.get(f"/v1/responses/{resp_id}").status_code == 404


def test_streamed_tool_call_pairs_with_follow_up_output(tmp_path) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(tool_parser="qwen3"))
        assert isinstance(server.generator, FakeLLM)
        server.generator.script(
            ScriptedOutput(
                steps=(
                    ScriptedStep(text="<tool_call>\n", token_ids=(5,)),
                    ScriptedStep(
                        text='{"name": "exec", "arguments": {"cmd": "ls"}}\n</tool_call>',
                        token_ids=(6,),
                        finish_reason="stop",
                    ),
                )
            ),
            ScriptedOutput(steps=(ScriptedStep(text="ok", token_ids=(7,), finish_reason="stop"),)),
        )
        client = env.client(server.app)

        first = client.post(
            "/v1/responses",
            json={
                "model": "fake-model",
                "input": "hi",
                "stream": True,
                "store": True,
                "tools": [
                    {
                        "type": "function",
                        "name": "exec",
                        "parameters": {
                            "type": "object",
                            "properties": {"cmd": {"type": "string"}},
                        },
                    }
                ],
            },
        )
        assert first.status_code == 200
        events = _parse_sse_events(first.text)
        emitted_calls = [
            e["item"]
            for e in events
            if e.get("type") == "response.output_item.done"
            and e.get("item", {}).get("type") == "function_call"
        ]
        assert len(emitted_calls) == 1
        completed = [e for e in events if e.get("type") == "response.completed"][0]["response"]
        resp_id = completed["id"]
        call_items = [item for item in completed["output"] if item["type"] == "function_call"]
        assert len(call_items) == 1
        fetched = client.get(f"/v1/responses/{resp_id}")
        assert fetched.status_code == 200, fetched.text
        fetched_calls = [
            item for item in fetched.json()["output"] if item["type"] == "function_call"
        ]
        assert len(fetched_calls) == 1
        for field in ("id", "call_id", "name", "arguments"):
            assert emitted_calls[0][field] == call_items[0][field] == fetched_calls[0][field]
        streamed_call_id = emitted_calls[0]["call_id"]

        follow_up = client.post(
            "/v1/responses",
            json={
                "model": "fake-model",
                "input": [_tool_result_item(call_id=streamed_call_id, output="done")],
                "previous_response_id": resp_id,
                "stream": False,
                "store": True,
            },
        )
        assert follow_up.status_code == 200, follow_up.text
        history = asyncio.run(
            server.conversation_store.get_conversation_history(follow_up.json()["id"])
        )
        dict_history = [m for m in history if isinstance(m, dict)]
        assert len(dict_history) == len(history)
        call_pos = [
            i
            for i, m in enumerate(dict_history)
            if any(c.get("id") == streamed_call_id for c in (m.get("tool_calls") or []))
        ]
        result_pos = [
            i
            for i, m in enumerate(dict_history)
            if m.get("role") == "tool" and m.get("tool_call_id") == streamed_call_id
        ]
        assert call_pos and result_pos and call_pos[0] < result_pos[0]


def test_streamed_store_false_and_disabled_store_persist_nothing(tmp_path) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig())
        assert isinstance(server.generator, FakeLLM)
        server.generator.script(
            ScriptedOutput(
                steps=(ScriptedStep(text="hello", token_ids=(6,), finish_reason="stop"),)
            ),
            ScriptedOutput(steps=(ScriptedStep(text="ok", token_ids=(7,), finish_reason="stop"),)),
            ScriptedOutput(steps=(ScriptedStep(text="ok", token_ids=(7,), finish_reason="stop"),)),
        )
        client = env.client(server.app)

        # Turn 1 stored; turn 2 store=False must still read turn 1 without storing turn 2.
        r1 = client.post(
            "/v1/responses",
            json={"model": "fake-model", "input": "hi", "stream": True, "store": True},
        )
        r1_id = [e for e in _parse_sse_events(r1.text) if e.get("type") == "response.completed"][0][
            "response"
        ]["id"]

        r2 = client.post(
            "/v1/responses",
            json={
                "model": "fake-model",
                "input": "ok",
                "previous_response_id": r1_id,
                "stream": True,
                "store": False,
            },
        )
        assert r2.status_code == 200
        r2_id = [e for e in _parse_sse_events(r2.text) if e.get("type") == "response.completed"][0][
            "response"
        ]["id"]
        assert client.get(f"/v1/responses/{r2_id}").status_code == 404
        assert r2_id not in server.conversation_store.response_to_conversation

        # Fresh store=False streamed turn persists nothing.
        r3 = client.post(
            "/v1/responses",
            json={"model": "fake-model", "input": "hi", "stream": True, "store": False},
        )
        r3_id = [e for e in _parse_sse_events(r3.text) if e.get("type") == "response.completed"][0][
            "response"
        ]["id"]
        assert client.get(f"/v1/responses/{r3_id}").status_code == 404

    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(
            AggConfig(env=(("TRTLLM_RESPONSES_API_DISABLE_STORE", "1"),))
        )
        assert isinstance(server.generator, FakeLLM)
        server.generator.script(
            ScriptedOutput(
                steps=(ScriptedStep(text="hello", token_ids=(6,), finish_reason="stop"),)
            )
        )
        client = env.client(server.app)
        resp = client.post(
            "/v1/responses",
            json={"model": "fake-model", "input": "hi", "stream": True, "store": True},
        )
        assert resp.status_code == 200
        disabled_events = _parse_sse_events(resp.text)
        assert not [e for e in disabled_events if e.get("type") in ("error", "response.failed")]
        disabled_completed = [e for e in disabled_events if e.get("type") == "response.completed"]
        assert len(disabled_completed) == 1
        output_texts = [
            part["text"]
            for item in disabled_completed[0]["response"]["output"]
            if item.get("type") == "message"
            for part in item.get("content", [])
            if part.get("type") == "output_text"
        ]
        assert output_texts == ["hello"]
        assert not server.conversation_store.responses
        assert not server.conversation_store.response_to_conversation


def test_streamed_incomplete_response_is_stored_and_failed_stream_is_not(tmp_path) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig())
        assert isinstance(server.generator, FakeLLM)
        server.generator.script(
            ScriptedOutput(
                steps=(ScriptedStep(text="hello", token_ids=(6,), finish_reason="length"),)
            ),
            ScriptedOutput(
                steps=(ScriptedStep(text="hello", token_ids=(6,), finish_reason="timeout"),)
            ),
            ScriptedOutput(
                steps=(ScriptedStep(text="hello", token_ids=(6,), finish_reason="cancelled"),)
            ),
            ScriptedOutput(
                steps=(),
                raise_after_steps=RequestError("boom"),
            ),
        )
        client = env.client(server.app)

        incomplete = client.post(
            "/v1/responses",
            json={"model": "fake-model", "input": "hi", "stream": True, "store": True},
        )
        assert incomplete.status_code == 200
        inc_events = _parse_sse_events(incomplete.text)
        inc_resp = [e for e in inc_events if e.get("type") == "response.incomplete"][0]["response"]
        fetched = client.get(f"/v1/responses/{inc_resp['id']}")
        assert fetched.status_code == 200
        assert fetched.json()["status"] == "incomplete"
        assert fetched.json()["incomplete_details"] == {"reason": "max_output_tokens"}

        timed_out = client.post(
            "/v1/responses",
            json={"model": "fake-model", "input": "hi", "stream": True, "store": True},
        )
        assert timed_out.status_code == 200
        timeout_events = _parse_sse_events(timed_out.text)
        timeout_resp = [e for e in timeout_events if e.get("type") == "response.failed"][0][
            "response"
        ]
        assert timeout_resp["status"] == "failed"
        assert client.get(f"/v1/responses/{timeout_resp['id']}").status_code == 404
        assert timeout_resp["id"] not in server.conversation_store.response_to_conversation

        cancelled = client.post(
            "/v1/responses",
            json={"model": "fake-model", "input": "hi", "stream": True, "store": True},
        )
        assert cancelled.status_code == 200
        cancelled_events = _parse_sse_events(cancelled.text)
        cancelled_resp = [e for e in cancelled_events if e.get("type") == "response.completed"][0][
            "response"
        ]
        assert cancelled_resp["status"] == "cancelled"
        assert client.get(f"/v1/responses/{cancelled_resp['id']}").status_code == 404
        assert cancelled_resp["id"] not in server.conversation_store.response_to_conversation

        with TestClient(server.app, raise_server_exceptions=False) as no_raise_client:
            failed = no_raise_client.post(
                "/v1/responses",
                json={"model": "fake-model", "input": "hi", "stream": True, "store": True},
            )
            assert failed.status_code == 200
            fail_events = _parse_sse_events(failed.text)
            fail_resp = [e for e in fail_events if e.get("type") == "response.failed"][0][
                "response"
            ]
            assert no_raise_client.get(f"/v1/responses/{fail_resp['id']}").status_code == 404
            assert fail_resp["id"] not in server.conversation_store.response_to_conversation


def test_streaming_processor_without_store_is_picklable() -> None:
    request = ResponsesRequest(model="fake-model", input="hi", stream=True, store=True)
    processor = ResponsesStreamingProcessor(
        request=request,
        sampling_params=request.to_sampling_params(),
        model_name="fake-model",
        conversation_store=None,
        enable_store=False,
        use_harmony=False,
    )
    restored = pickle.loads(pickle.dumps(processor))
    assert restored.conversation_store is None
    assert restored.enable_store is False
