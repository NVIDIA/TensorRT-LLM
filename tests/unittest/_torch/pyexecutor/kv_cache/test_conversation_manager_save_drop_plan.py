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
"""CPU-only unit tests for ConversationManager.save_drop_plan host fast paths."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    ConversationManager,
    _has_droppable_lifecycles,
    _prefix_digests,
    _RetainedTurn,
    _token_words,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    GpuCacheTierConfig,
    KVCacheManagerConfig,
    ReusePolicy,
    ReuseScope,
    SsmLayerConfig,
)

pytestmark = pytest.mark.cpu_only


def _make_request(
    request_id: int,
    tokens: np.ndarray | list[int] | None = None,
    *,
    conversation_id: str = "conv-1",
    multimodal: bool = False,
    multimodal_hashes_only: bool = False,
    prompt_embeds: object | None = None,
) -> SimpleNamespace:
    req = SimpleNamespace(
        py_request_id=request_id,
        is_dummy_request=False,
        py_conversation_params=SimpleNamespace(conversation_id=conversation_id),
        cache_salt=None,
        lora_task_id=None,
        multimodal_hashes=[[b"abc"]] if (multimodal or multimodal_hashes_only) else None,
        multimodal_positions=[0] if multimodal else None,
        multimodal_lengths=[4] if multimodal else None,
        py_prompt_embeds=prompt_embeds,
    )
    if tokens is not None:
        req.get_tokens_view = lambda beam=0: tokens
    return req


def test_has_droppable_lifecycles_classification() -> None:
    gpu_tiers = [GpuCacheTierConfig(quota=1 << 20)]
    full_attn_only = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=gpu_tiers,
        commit_min_snapshot=True,
        layers=[
            AttentionLayerConfig(
                layer_id=0,
                buffers=[BufferConfig(role="key", size=64)],
                sliding_window_size=None,
                reuse_policy=ReusePolicy.REQUIRED,
            ),
            # Private SWA and SSM buffers never enter planCommittedBlockDrop.
            AttentionLayerConfig(
                layer_id=1,
                buffers=[BufferConfig(role="key", size=64, reuse_policy=ReusePolicy.PRIVATE)],
                sliding_window_size=128,
                reuse_policy=ReusePolicy.REQUIRED,
            ),
            SsmLayerConfig(
                layer_id=2,
                buffers=[BufferConfig(role="state", size=64)],
                reuse_policy=ReusePolicy.PRIVATE,
            ),
        ],
    )
    assert _has_droppable_lifecycles(full_attn_only) is False

    with_swa = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=gpu_tiers,
        layers=[
            AttentionLayerConfig(
                layer_id=0,
                buffers=[BufferConfig(role="key", size=64)],
                sliding_window_size=128,
                reuse_policy=ReusePolicy.REQUIRED,
            )
        ],
    )
    assert _has_droppable_lifecycles(with_swa) is True

    with_ssm = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=gpu_tiers,
        commit_min_snapshot=True,
        layers=[
            SsmLayerConfig(
                layer_id=0,
                buffers=[BufferConfig(role="state", size=64)],
                reuse_policy=ReusePolicy.REQUIRED,
            )
        ],
    )
    assert _has_droppable_lifecycles(with_ssm) is True

    non_private_region = SimpleNamespace(
        layers=full_attn_only.layers,
        regions=[SimpleNamespace(reuse_policy=ReusePolicy.REQUIRED)],
    )
    assert _has_droppable_lifecycles(non_private_region) is True


def test_save_drop_plan_full_attention_bypass_skips_native_drop_plan() -> None:
    mgr = ConversationManager(
        max_num_turns=2, drop_extended_turns=True, has_droppable_lifecycles=False
    )
    req = _make_request(1, tokens=np.arange(100, dtype=np.int32))
    mgr.prepare_request(req)

    kv_cache = MagicMock()
    kv_cache.num_committed_tokens = 96
    kv_cache.tokens_per_block = 32
    kv_cache._get_committed_prefix_key.return_value = b"prefix-key-96"

    mgr.save_drop_plan(req, kv_cache)

    kv_cache.plan_committed_block_drop.assert_not_called()
    kv_cache._get_committed_prefix_key.assert_called_once_with(96)
    assert mgr.num_conversations == 0


def test_retain_and_drop_extended_zero_copy_view_matches_committed_tokens() -> None:
    mgr = ConversationManager(
        max_num_turns=4, drop_extended_turns=True, has_droppable_lifecycles=True
    )
    scope = ReuseScope(lora_id=None, salt=None)

    turn1_tokens = np.arange(1, 65, dtype=np.int32)
    turn2_tokens = np.concatenate([turn1_tokens, np.arange(100, 132, dtype=np.int32)])
    fork_tokens = np.arange(500, 564, dtype=np.int32)

    class _NoCommittedTokensAccessCache:
        def __init__(self, num_committed: int, drop_handle: MagicMock) -> None:
            self.num_committed_tokens = num_committed
            self.tokens_per_block = 32
            self.reuse_scope = scope
            self._drop_handle = drop_handle

        @property
        def committed_tokens(self) -> list[int]:
            raise AssertionError("text-only fast path must not materialize committed_tokens")

        def plan_committed_block_drop(self) -> MagicMock:
            return self._drop_handle

        def _get_committed_prefix_key(self, length: int) -> bytes:
            return f"k-{length}".encode()

    drop1, drop_fork, drop2 = MagicMock(), MagicMock(), MagicMock()

    req1 = _make_request(1, tokens=turn1_tokens)
    mgr.prepare_request(req1)
    mgr.save_drop_plan(req1, _NoCommittedTokensAccessCache(64, drop1))

    req_fork = _make_request(2, tokens=fork_tokens)
    mgr.prepare_request(req_fork)
    mgr.save_drop_plan(req_fork, _NoCommittedTokensAccessCache(64, drop_fork))

    # Turn 2 extends Turn 1, so it drops drop1 and keeps drop_fork.
    req2 = _make_request(3, tokens=turn2_tokens)
    mgr.prepare_request(req2)
    mgr.save_drop_plan(req2, _NoCommittedTokensAccessCache(96, drop2))

    drop1.drop.assert_called_once_with()
    drop_fork.drop.assert_not_called()
    drop2.drop.assert_not_called()

    # The zero-copy memoryview digest matches _token_words byte-for-byte.
    state = mgr._conversation_states[("conv-1", None, None)]
    expected_digest = _prefix_digests(_token_words(turn2_tokens.tolist()), [96])[96]
    assert state.retained_turns[-1].committed_digest == expected_digest


@pytest.mark.parametrize(
    ("request_kwargs",),
    [
        ({"multimodal": True},),
        ({"multimodal_hashes_only": True},),
        ({"prompt_embeds": object()},),
    ],
)
def test_retain_and_drop_extended_non_text_falls_back_to_committed_tokens(
    request_kwargs: dict[str, object],
) -> None:
    mgr = ConversationManager(
        max_num_turns=2, drop_extended_turns=True, has_droppable_lifecycles=True
    )
    scope = ReuseScope(lora_id=None, salt=None)
    # Non-text committed_tokens carry digest entries that differ from the raw token view.
    augmented_committed = [1, 2, b"\x01" * 8, SimpleNamespace(digest=b"\x02" * 8)]
    raw_view = np.array([1, 2, 999, 4], dtype=np.int32)

    req = _make_request(1, tokens=raw_view, **request_kwargs)
    mgr.prepare_request(req)
    drop_handle = MagicMock()
    kv_cache = SimpleNamespace(
        num_committed_tokens=4,
        tokens_per_block=4,
        reuse_scope=scope,
        committed_tokens=augmented_committed,
        plan_committed_block_drop=lambda: drop_handle,
        _get_committed_prefix_key=lambda length: b"augmented-key",
    )
    mgr.save_drop_plan(req, kv_cache)

    state = mgr._conversation_states[("conv-1", None, None)]
    expected_digest = _prefix_digests(_token_words(augmented_committed), [4])[4]
    assert state.retained_turns[-1].committed_digest == expected_digest


def test_subclass_three_arg_retain_override_remains_compatible() -> None:
    calls: list[tuple[object, object, object]] = []

    class _ThreeArgSubclass(ConversationManager):
        def _retain_and_drop_extended(self, state, drop_handle, kv_cache) -> _RetainedTurn:
            calls.append((state, drop_handle, kv_cache))
            return super()._retain_and_drop_extended(state, drop_handle, kv_cache)

    mgr = _ThreeArgSubclass(max_num_turns=2, drop_extended_turns=True)
    scope = ReuseScope(lora_id=None, salt=None)
    tokens = np.arange(1, 5, dtype=np.int32)
    req = _make_request(1, tokens=tokens)
    mgr.prepare_request(req)
    drop_handle = MagicMock()
    kv_cache = SimpleNamespace(
        num_committed_tokens=4,
        tokens_per_block=4,
        reuse_scope=scope,
        committed_tokens=tokens.tolist(),
        plan_committed_block_drop=lambda: drop_handle,
        _get_committed_prefix_key=lambda length: b"sub-key",
    )
    mgr.save_drop_plan(req, kv_cache)

    assert len(calls) == 1
    assert calls[0][1] is drop_handle
    assert calls[0][2] is kv_cache
