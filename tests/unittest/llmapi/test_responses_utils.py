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
from unittest.mock import patch

import pytest
from openai_harmony import Message

from tensorrt_llm.serve import responses_utils
from tensorrt_llm.serve.responses_utils import ConversationHistoryStore

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def progress_checked_store(monkeypatch: pytest.MonkeyPatch) -> ConversationHistoryStore:
    store = ConversationHistoryStore()
    pop_conversation = store._pop_conversation_by_conversation_id

    def pop_with_progress_check(conversation_id: str, *args: int) -> None:
        previous_length = len(store.conversations[conversation_id])
        pop_conversation(conversation_id, *args)
        # Fail a non-progressing regression instead of hanging the test runner.
        assert len(store.conversations[conversation_id]) < previous_length

    monkeypatch.setattr(store, "_pop_conversation_by_conversation_id", pop_with_progress_check)
    return store


def _message(
    role: str, content: str, use_harmony: bool, channel: str | None = None
) -> Message | dict[str, str]:
    if not use_harmony:
        return {"role": role, "content": content}
    message = Message.from_role_and_content(role, content)
    return message.with_channel(channel) if channel is not None else message


def _turns(count: int):
    messages = []
    for index in range(count):
        messages.extend(
            [
                {
                    "role": "user",
                    "content": f"user {index}",
                },
                {
                    "role": "assistant",
                    "content": f"assistant {index}",
                },
            ]
        )
    return messages


_FINAL = {"role": "assistant", "content": "final"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "history, output, expected",
    [
        (_turns(2), [], _turns(2)),
        (_turns(2), [_FINAL], [*_turns(2)[2:], _FINAL]),
        (_turns(4), [], _turns(4)[4:]),
    ],
    ids=[
        "at-capacity",
        "past-capacity",
        "several-turns-past-capacity",
    ],
)
async def test_store_response_trims_pre_stored_request_conversation(
    history: list, output: list, expected: list
) -> None:
    """A conversation past capacity loses its oldest turns; one at capacity is kept whole."""
    store = ConversationHistoryStore(resp_capacity=1)
    assert store.conversation_capacity == len(_turns(2))

    await store.store_messages("resp_1", history, prev_resp_id=None)
    await store.store_response(SimpleNamespace(id="resp_1"), output, prev_resp_id=None)

    assert await store.get_conversation_history("resp_1") == expected


@pytest.mark.asyncio
async def test_store_response_trims_previous_response_conversation(monkeypatch):
    store = ConversationHistoryStore(resp_capacity=1)

    await store.store_messages("resp_prev", _turns(2), prev_resp_id=None)

    def fail_if_unmapped_response_id_is_used(_):
        raise AssertionError("conversation trim used an unmapped response id")

    monkeypatch.setattr(store, "_pop_conversation", fail_if_unmapped_response_id_is_used)

    await store.store_response(
        SimpleNamespace(id="resp_next"),
        [
            {
                "role": "assistant",
                "content": "next",
            }
        ],
        prev_resp_id="resp_prev",
    )

    assert await store.get_conversation_history("resp_next") == [
        *_turns(2)[2:],
        {"role": "assistant", "content": "next"},
    ]
    assert await store.get_conversation_history("resp_prev") == _turns(2)


@pytest.mark.asyncio
@pytest.mark.parametrize("gone", ["deleted", "evicted"])
@pytest.mark.parametrize("method", ["store_response", "store_messages"])
async def test_a_continuation_leaves_its_predecessor_whole(
    method: str, gone: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every response owns its history, so removing a continuation keeps the predecessor's."""
    store = ConversationHistoryStore(resp_capacity=2)
    await store.store_messages("resp_a", _turns(1), prev_resp_id=None)
    await store.store_response(SimpleNamespace(id="resp_a"), [], prev_resp_id=None)
    reply = _turns(2)[2:]
    if method == "store_response":
        await store.store_response(SimpleNamespace(id="resp_b"), reply, prev_resp_id="resp_a")
    else:
        await store.store_messages("resp_b", _turns(2), prev_resp_id="resp_a")
        await store.store_response(SimpleNamespace(id="resp_b"), [], prev_resp_id="resp_a")
    assert await store.get_conversation_history("resp_b") == _turns(2)
    removed = store.response_to_conversation["resp_b"]
    assert store.conversation_to_response[removed] == "resp_b"
    if gone == "deleted":
        assert await store.pop_response("resp_b")
    else:
        await store.load_response("resp_a")
        await store.store_response(SimpleNamespace(id="resp_c"), [], prev_resp_id=None)
        assert await store.load_response("resp_b") is None
    # The removed response's own history goes with it.
    assert removed not in store.conversations
    assert removed not in store.conversation_to_response
    assert "resp_b" not in store.response_to_conversation
    assert await store.get_conversation_history("resp_b") == []
    assert not await store.pop_response("resp_b")
    assert await store.get_conversation_history("resp_a") == _turns(1)
    await store.store_response(SimpleNamespace(id="resp_d"), _turns(1), prev_resp_id="resp_a")
    assert await store.get_conversation_history("resp_d") == _turns(1) * 2
    # Continuing from the removed response warns and starts an empty history.
    warnings = []
    monkeypatch.setattr(responses_utils.logger, "warning", warnings.append)
    await store.store_response(SimpleNamespace(id="resp_e"), _turns(1), prev_resp_id="resp_b")
    assert await store.get_conversation_history("resp_e") == _turns(1)
    assert len(warnings) == 1 and "resp_b" in warnings[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_harmony", [False, True], ids=["chat", "harmony"])
@pytest.mark.parametrize("prefix_roles", [(), ("system",), ("system", "developer")])
async def test_store_messages_trims_unfinished_user_history(
    progress_checked_store: ConversationHistoryStore,
    use_harmony: bool,
    prefix_roles: tuple[str, ...],
) -> None:
    store = progress_checked_store
    prefix = [_message(role, role, use_harmony) for role in prefix_roles]
    inputs = [_message("user", str(i), use_harmony) for i in range(store.conversation_capacity + 1)]

    # Instruction prefixes make the overflow larger than one. Avoid a full
    # history scan for each message even when several have to be evicted.
    with patch.object(
        store,
        "_pop_conversation_by_conversation_id",
        wraps=store._pop_conversation_by_conversation_id,
    ) as pop:
        await store.store_messages("resp_1", prefix + inputs, prev_resp_id=None)
    pop.assert_called_once()

    history = await store.get_conversation_history("resp_1")
    assert history == prefix + inputs[-(store.conversation_capacity - len(prefix)) :]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_harmony", [False, True], ids=["chat", "harmony"])
async def test_store_messages_trims_complete_turns_with_instructions(
    progress_checked_store: ConversationHistoryStore, use_harmony: bool
) -> None:
    store = progress_checked_store
    prefix = [_message(role, role, use_harmony) for role in ("system", "developer")]
    turns = [
        _message(role, str(i), use_harmony, channel="final" if role == "assistant" else None)
        for i in range(40)
        for role in ("user", "assistant")
    ]

    await store.store_messages("resp_1", prefix + turns, prev_resp_id=None)

    history = await store.get_conversation_history("resp_1")
    assert history == prefix + turns[-(store.conversation_capacity - len(prefix)) :]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_harmony", [False, True], ids=["chat", "harmony"])
@pytest.mark.parametrize("message_count", [0, 63, 64])
async def test_store_messages_keeps_history_within_capacity(
    progress_checked_store: ConversationHistoryStore, use_harmony: bool, message_count: int
) -> None:
    store = progress_checked_store
    messages = [_message("user", str(i), use_harmony) for i in range(message_count)]

    await store.store_messages("resp_1", list(messages), prev_resp_id=None)

    assert await store.get_conversation_history("resp_1") == messages


@pytest.mark.asyncio
@pytest.mark.parametrize("use_harmony", [False, True], ids=["chat", "harmony"])
async def test_store_messages_bounds_instruction_only_history(
    progress_checked_store: ConversationHistoryStore, use_harmony: bool
) -> None:
    store = progress_checked_store
    messages = [
        _message("system", str(i), use_harmony) for i in range(store.conversation_capacity + 1)
    ]

    await store.store_messages("resp_1", list(messages), prev_resp_id=None)

    assert (
        await store.get_conversation_history("resp_1") == messages[-store.conversation_capacity :]
    )


@pytest.mark.asyncio
async def test_store_response_trims_harmony_history_without_final_channel(
    progress_checked_store: ConversationHistoryStore,
) -> None:
    store = progress_checked_store
    prefix = [_message(role, role, True) for role in ("system", "developer")]
    inputs = [_message("user", "question", True)]
    await store.store_messages("resp_1", prefix + inputs, prev_resp_id=None)
    outputs = [
        _message("assistant", str(i), True, channel="analysis")
        for i in range(store.conversation_capacity + 1)
    ]

    await store.store_response(SimpleNamespace(id="resp_1"), outputs, prev_resp_id=None)

    history = await store.get_conversation_history("resp_1")
    assert history == prefix + outputs[-(store.conversation_capacity - len(prefix)) :]


@pytest.mark.asyncio
async def test_store_messages_trims_unfinished_tail_after_completed_turn(
    progress_checked_store: ConversationHistoryStore,
) -> None:
    store = progress_checked_store
    instructions = [_message(role, role, False) for role in ("system", "developer")]
    inputs = [_message("user", str(i), False) for i in range(store.conversation_capacity)]
    messages = [instructions[0], *_turns(1), inputs[0], instructions[1], *inputs[1:]]

    await store.store_messages("resp_1", messages, prev_resp_id=None)

    assert await store.get_conversation_history("resp_1") == instructions + inputs[2:]
