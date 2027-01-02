# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Conversation completion ordering and native block-key retention checks."""

from collections import deque
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import ConversationManager
from tensorrt_llm.runtime import kv_cache_manager_v2 as native


def _request(request_id: int, salt: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        py_request_id=request_id,
        is_dummy_request=False,
        py_conversation_params=SimpleNamespace(conversation_id="shared"),
        cache_salt=salt,
        lora_task_id=None,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("completion", ["finish", "empty_plan", "clear"])
def test_overlapping_completion_after_owner_cleanup(completion: str) -> None:
    manager = ConversationManager(max_num_turns=1)
    owner, overlapping = _request(1), _request(2)
    manager.prepare_request(owner)
    manager.prepare_request(overlapping)
    cache = MagicMock(num_committed_tokens=4, tokens_per_block=4)
    cache.plan_committed_block_drop.return_value = None
    if completion == "finish":
        manager.finish_request(owner)
    elif completion == "empty_plan":
        manager.save_drop_plan(owner, cache)
    else:
        manager.clear()
    cache.reset_mock()
    manager.save_drop_plan(overlapping, cache)
    cache.plan_committed_block_drop.assert_not_called()
    assert not manager._conversation_states


@pytest.fixture
def native_cache() -> Iterator[SimpleNamespace]:
    torch.empty(1, device="cuda")
    stream = torch.cuda.Stream()
    manager = native.KVCacheManager(
        native.KVCacheManagerConfig(
            tokens_per_block=4,
            cache_tiers=[native.GpuCacheTierConfig(quota=1 << 20)],
            layers=[
                native.AttentionLayerConfig(
                    layer_id=0,
                    buffers=[native.BufferConfig(role="key", size=256)],
                    sliding_window_size=8,
                )
            ],
        )
    )
    conversation = ConversationManager(max_num_turns=1)
    caches = []

    def create(tokens: list[int], salt: str | None = None) -> native._KVCache:
        cache = manager.create_kv_cache(native.ReuseScope(salt=salt), tokens)
        caches.append(cache)
        assert cache.resume(stream.cuda_stream)
        assert cache.resize(len(tokens), len(tokens))
        cache.commit(tokens[cache.num_committed_tokens :])
        cache.stop_committing()
        return cache

    try:
        yield SimpleNamespace(manager=manager, conversation=conversation, create=create)
    finally:
        conversation.clear()
        for cache in caches:
            if cache.status != native._KVCache.Status.CLOSED:
                cache.close()
        manager.shutdown()


def test_cached_block_keys_match_native_hash_chain(native_cache: SimpleNamespace) -> None:
    tokens = list(range(16))
    cache = native_cache.create(tokens, "scope")
    for length in (4, 8, 16):
        keys = native.sequence_to_blockchain_keys(4, cache.reuse_scope, tokens[:length])
        assert cache._get_committed_prefix_key(length) == deque(keys, maxlen=1)[0][1]
    assert cache._get_committed_prefix_key(0) is None
    assert cache._get_committed_prefix_key(20) is None
    lengths = (16, 0, 4, 7, 20, 4)
    assert cache._get_committed_prefix_keys(lengths) == [
        cache._get_committed_prefix_key(n) for n in lengths
    ]
    assert cache._get_committed_prefix_keys([]) == []
    cache.close()
    assert cache._get_committed_prefix_key(4) is None
    assert cache._get_committed_prefix_keys([4, 16]) == [None, None]


def test_oldest_plan_evicts_beyond_turn_limit_native(native_cache: SimpleNamespace) -> None:
    """The retention limit bounds every history under the conversation, forks included.

    Under ``max_num_turns=2`` a fork keeps the older branch within the limit; the
    third turn, continuing or not, evicts the oldest plan. Retained states never
    leave the conversation boundless because a fork queued behind them.
    """
    conversation = native_cache.conversation
    assert conversation._max_num_turns == 1
    a_tokens = list(range(16))
    first = native_cache.create(a_tokens, "scope")
    conversation.prepare_request(_request(1, "scope"))
    conversation.save_drop_plan(_request(1, "scope"), first)
    first.close()
    scope = native.ReuseScope(salt="scope")
    assert native_cache.manager.probe_reuse(scope, a_tokens) == len(a_tokens)

    # An unrelated history in the same conversation queues its own plan; under
    # max_num_turns=1 the oldest plan is evicted, keeping the bound.
    b_tokens = list(range(100, 116))
    second = native_cache.create(b_tokens, "scope")
    conversation.prepare_request(_request(2, "scope"))
    conversation.save_drop_plan(_request(2, "scope"), second)
    second.close()
    assert native_cache.manager.probe_reuse(scope, a_tokens) == 0
    assert native_cache.manager.probe_reuse(scope, b_tokens) == len(b_tokens)


def test_cached_forks_keep_older_plans_within_the_limit(native_cache: SimpleNamespace) -> None:
    """With spare capacity a fork must not evict the earlier branch's plan."""
    conversation = native_cache.conversation
    conversation._max_num_turns = 2
    a_tokens = list(range(16))
    first = native_cache.create(a_tokens, "scope")
    conversation.prepare_request(_request(1, "scope"))
    conversation.save_drop_plan(_request(1, "scope"), first)
    first.close()
    scope = native.ReuseScope(salt="scope")
    assert native_cache.manager.probe_reuse(scope, a_tokens) == len(a_tokens)

    # A fork fills the second slot without evicting the first branch.
    b_tokens = list(range(100, 116))
    second = native_cache.create(b_tokens, "scope")
    conversation.prepare_request(_request(2, "scope"))
    conversation.save_drop_plan(_request(2, "scope"), second)
    second.close()
    assert native_cache.manager.probe_reuse(scope, a_tokens) == len(a_tokens)

    # A third history evicts the oldest plan; the limit still bounds retained state.
    c_tokens = list(range(200, 216))
    third = native_cache.create(c_tokens, "scope")
    conversation.prepare_request(_request(3, "scope"))
    conversation.save_drop_plan(_request(3, "scope"), third)
    third.close()
    assert native_cache.manager.probe_reuse(scope, a_tokens) == 0
    assert native_cache.manager.probe_reuse(scope, b_tokens) == len(b_tokens)
    assert native_cache.manager.probe_reuse(scope, c_tokens) == len(c_tokens)


@pytest.mark.cpu_only
@pytest.mark.parametrize("media_kind", ["multimodal_hashes", "prompt_embeds", "embedding_table"])
def test_drop_extended_turns_text_fast_path_then_media_and_tail_replace(media_kind: str) -> None:
    """Fast-path text turn extended by media or edited in its tail.

    Appending media or prompt embeddings after the old tail drops the extended
    text turn and preserves an unrelated older branch under max_num_turns=2;
    replacing a token inside the old tail does not match.
    """
    conv = ConversationManager(max_num_turns=2, drop_extended_turns=True)
    scope = object()
    tpb = 4

    def _req(
        rid: int,
        tokens: list[int],
        *,
        with_media: bool = False,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            py_request_id=rid,
            is_dummy_request=False,
            py_conversation_params=SimpleNamespace(conversation_id="shared"),
            cache_salt="s",
            lora_task_id=None,
            multimodal_hashes=(
                [[1]] if (with_media and media_kind == "multimodal_hashes") else None
            ),
            multimodal_positions=None,
            multimodal_lengths=None,
            py_prompt_embeds=(object() if (with_media and media_kind == "prompt_embeds") else None),
            prompt_embedding_table=object()
            if with_media and media_kind == "embedding_table"
            else None,
            get_tokens_view=lambda beam=0: list(tokens),
        )

    def _fake_cache(tokens: list[object]) -> SimpleNamespace:
        handle = MagicMock()

        def _prefix_key(length: int) -> bytes | None:
            if length == 0 or length > len(tokens) or length % tpb != 0:
                return None
            return repr(tuple(tokens[:length])).encode()

        return SimpleNamespace(
            tokens_per_block=tpb,
            num_committed_tokens=len(tokens),
            reuse_scope=scope,
            committed_tokens=list(tokens),
            plan_committed_block_drop=lambda: handle,
            _get_committed_prefix_key=_prefix_key,
            handle=handle,
        )

    # 1) Unrelated older branch + fast-path text turn (1 full block + 2-token tail).
    other_tokens = [100, 101, 102, 103, 104, 105]
    text_tokens = [1, 2, 3, 4, 5, 6]
    other_req = _req(1, other_tokens)
    text_req = _req(2, text_tokens)
    other_cache = _fake_cache(other_tokens)
    text_cache = _fake_cache(text_tokens)

    conv.prepare_request(other_req)
    conv.save_drop_plan(other_req, other_cache)
    conv.prepare_request(text_req)
    conv.save_drop_plan(text_req, text_cache)
    state = conv._conversation_states[("shared", None, "s")]
    assert len(state.retained_turns) == 2
    assert state.retained_turns[1].committed_digest == b""
    assert state.retained_turns[1].full_prefix_key is not None

    # Appending media after the old tail extends the fast-path text turn: drop text_req,
    # preserve other_req under max_num_turns=2.
    media_ext_tokens: list[object] = [*text_tokens, b"img-0", b"img-1"]
    media_ext_req = _req(3, text_tokens + [999, 999], with_media=True)
    media_ext_cache = _fake_cache(media_ext_tokens)
    conv.prepare_request(media_ext_req)
    conv.save_drop_plan(media_ext_req, media_ext_cache)

    text_cache.handle.drop.assert_called_once_with()
    other_cache.handle.drop.assert_not_called()
    assert len(state.retained_turns) == 2

    # 2) Replacing a token inside the old text tail (either with another text token or media)
    # must NOT drop the old text turn as extended.
    for replacement in (99, b"img-in-tail"):
        conv2 = ConversationManager(max_num_turns=2, drop_extended_turns=True)
        o_req = _req(10, other_tokens)
        t_req = _req(11, text_tokens)
        o_cache = _fake_cache(other_tokens)
        t_cache = _fake_cache(text_tokens)
        conv2.prepare_request(o_req)
        conv2.save_drop_plan(o_req, o_cache)
        conv2.prepare_request(t_req)
        conv2.save_drop_plan(t_req, t_cache)

        edited_tokens: list[object] = [1, 2, 3, 4, 5, replacement, b"img-after"]
        # Keep the raw IDs identical when an embedding replaces the last text token.
        raw_tail = 99 if isinstance(replacement, int) else text_tokens[-1]
        ed_req = _req(12, [*text_tokens[:-1], raw_tail, 999], with_media=True)
        ed_cache = _fake_cache(edited_tokens)
        conv2.prepare_request(ed_req)
        conv2.save_drop_plan(ed_req, ed_cache)

        t_cache.handle.drop.assert_not_called()
        o_cache.handle.drop.assert_called_once_with()


def test_drop_extended_turns_native_text_then_media_and_tail_replace(
    native_cache: SimpleNamespace,
) -> None:
    """Native C++ prefix-key and tail check when media follows a fast-path text turn.

    Appending media drops the extended text turn and keeps an older unrelated
    branch under max_num_turns=2; replacing a token inside the tail does not.
    """
    scope = native.ReuseScope(salt="scope")
    mm_after = native.gen_multimodal_cache_key_tokens(0, b"\xab" * 32, 2)
    mm_in_tail = native.gen_multimodal_cache_key_tokens(0, b"\xcd" * 32, 1)

    other_tokens = list(range(100, 108))
    text_tokens = list(range(10))  # tpb=4 -> 2 full blocks (8) + 2-token tail [8, 9]

    def _mm_req(rid: int, tokens: list[int], *, with_media: bool = False) -> SimpleNamespace:
        return SimpleNamespace(
            py_request_id=rid,
            is_dummy_request=False,
            py_conversation_params=SimpleNamespace(conversation_id="shared"),
            cache_salt="scope",
            lora_task_id=None,
            multimodal_hashes=[[1]] if with_media else None,
            multimodal_positions=None,
            multimodal_lengths=None,
            py_prompt_embeds=None,
            get_tokens_view=lambda beam=0: list(tokens),
        )

    # Case 1: append media after old tail -> drops text turn, preserves older unrelated branch.
    conv = ConversationManager(max_num_turns=2, drop_extended_turns=True)
    c_other = native_cache.create(other_tokens, "scope")
    conv.prepare_request(_mm_req(1, other_tokens))
    conv.save_drop_plan(_mm_req(1, other_tokens), c_other)
    c_other.close()

    c_text = native_cache.create(text_tokens, "scope")
    conv.prepare_request(_mm_req(2, text_tokens))
    conv.save_drop_plan(_mm_req(2, text_tokens), c_text)
    c_text.close()

    ext_tokens = [*text_tokens, *mm_after]
    c_ext = native_cache.create(ext_tokens, "scope")
    conv.prepare_request(_mm_req(3, text_tokens + [0, 0], with_media=True))
    conv.save_drop_plan(_mm_req(3, text_tokens + [0, 0], with_media=True), c_ext)
    c_ext.close()

    assert native_cache.manager.probe_reuse(scope, other_tokens) == len(other_tokens)
    assert native_cache.manager.probe_reuse(scope, ext_tokens) == len(ext_tokens)
    conv.clear()

    # Case 2: replace token inside old tail (index 9) with media -> does not match old text turn,
    # so the 2-turn cap evicts the older unrelated branch while keeping the unextended text turn.
    conv2 = ConversationManager(max_num_turns=2, drop_extended_turns=True)
    other_tokens_2 = list(range(200, 208))
    text_tokens_2 = list(range(300, 310))
    c_other2 = native_cache.create(other_tokens_2, "scope")
    conv2.prepare_request(_mm_req(4, other_tokens_2))
    conv2.save_drop_plan(_mm_req(4, other_tokens_2), c_other2)
    c_other2.close()

    c_text2 = native_cache.create(text_tokens_2, "scope")
    conv2.prepare_request(_mm_req(5, text_tokens_2))
    conv2.save_drop_plan(_mm_req(5, text_tokens_2), c_text2)
    c_text2.close()

    edited_tokens_2 = [*text_tokens_2[:-1], *mm_in_tail, *mm_after]
    c_edit2 = native_cache.create(edited_tokens_2, "scope")
    conv2.prepare_request(_mm_req(6, text_tokens_2 + [0, 0], with_media=True))
    conv2.save_drop_plan(_mm_req(6, text_tokens_2 + [0, 0], with_media=True), c_edit2)
    c_edit2.close()

    assert native_cache.manager.probe_reuse(scope, other_tokens_2) == 0
    assert native_cache.manager.probe_reuse(scope, text_tokens_2) >= 8
    assert native_cache.manager.probe_reuse(scope, edited_tokens_2) == len(edited_tokens_2)
    conv2.clear()
