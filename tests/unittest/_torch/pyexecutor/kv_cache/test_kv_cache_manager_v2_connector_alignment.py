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
"""How KVCacheManagerV2 aligns reuse matches for a whole-block connector.

A lookahead backoff can end a match just short of a block boundary, where a
connector that serves only from boundaries could offer nothing. The manager
then aligns the match down to a boundary, after applying the backoff, or drops
the backoff when the connector asks for whole local matches instead.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

pytestmark = pytest.mark.cpu_only

TOKENS_PER_BLOCK = 128


def _manager(
    *, backoff: int, partial_reuse: bool, connector: SimpleNamespace | None, is_draft: bool = False
) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager.reuse_match_backoff = backoff
    manager.enable_partial_reuse = partial_reuse
    manager.is_draft = is_draft
    manager._ledger_tokens_per_block = TOKENS_PER_BLOCK
    manager.kv_connector_manager = connector
    return manager


def _connector(whole_blocks: bool | str, *, capacity_only: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        capacity_only=capacity_only,
        requires_block_aligned_reuse=whole_blocks is True and not capacity_only,
    )


def _dropping_connector(drops: bool | str, *, capacity_only: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        capacity_only=capacity_only,
        drops_reuse_match_backoff=drops is True and not capacity_only,
    )


@pytest.mark.parametrize(
    "backoff, partial_reuse, connector, is_draft, expected",
    [
        (1, False, _connector(True), False, TOKENS_PER_BLOCK),
        # Sliding-window trimming can end a match mid-block even without backoff.
        (0, False, _connector(True), False, TOKENS_PER_BLOCK),
        # A whole-block connector overrides partial reuse.
        (1, True, _connector(True), False, TOKENS_PER_BLOCK),
        (1, False, _connector(False), False, 1),
        (1, False, None, False, 1),
        # A capacity-only connector serves nothing, so it never aligns.
        (1, False, _connector(True, capacity_only=True), False, 1),
        # The draft pool aligns too, so the joint claim stays on a boundary.
        (1, False, _connector(True), True, TOKENS_PER_BLOCK),
    ],
    ids=[
        "whole_block_connector_with_backoff",
        "no_backoff",
        "partial_reuse",
        "token_granular_connector",
        "no_connector",
        "capacity_only_connector",
        "draft_manager",
    ],
)
def test_reuse_match_alignment(
    backoff: int,
    partial_reuse: bool,
    connector: SimpleNamespace | None,
    is_draft: bool,
    expected: int,
) -> None:
    manager = _manager(
        backoff=backoff, partial_reuse=partial_reuse, connector=connector, is_draft=is_draft
    )
    assert manager._connector_reuse_match_alignment() == expected


@pytest.mark.parametrize(
    "is_draft, connector, expected",
    [
        (False, _dropping_connector(True), True),
        (False, _dropping_connector(False), False),
        # A mock answers truthily; only a declared True counts.
        (False, _dropping_connector("yes"), False),
        (False, None, False),
        (False, _dropping_connector(True, capacity_only=True), False),
        (True, _dropping_connector(True), False),
    ],
    ids=[
        "asked",
        "not_asked",
        "truthy_but_not_true",
        "no_connector",
        "capacity_only_connector",
        "draft",
    ],
)
def test_connector_drops_reuse_match_backoff(
    is_draft: bool, connector: SimpleNamespace | None, expected: bool
) -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager.is_draft = is_draft
    manager.kv_connector_manager = connector
    assert manager._connector_drops_reuse_match_backoff() is expected


@pytest.mark.parametrize(
    "backoff, matched, expected",
    [(0, 128, 128), (1, 128, 0), (1, 256, 128), (129, 256, 0)],
    # A connector that drops the backoff leaves reuse_match_backoff at 0: its offers stay whole.
    ids=[
        "no_or_dropped_backoff",
        "trims_a_lone_block",
        "trims_to_the_previous_block",
        "trims_to_nothing",
    ],
)
def test_external_prefix_keeps_native_lookahead(backoff: int, matched: int, expected: int) -> None:
    manager = _manager(backoff=backoff, partial_reuse=False, connector=None)
    manager.tokens_per_block = TOKENS_PER_BLOCK
    request = SimpleNamespace(prompt_len=512)
    assert manager._connector_safe_prefix_end(request, matched) == expected


def _forfeit_manager() -> KVCacheManagerV2:
    """A whole-block connector's manager with what releasing and updating a context request reads."""
    connector = Mock(capacity_only=False, requires_block_aligned_reuse=True)
    connector.has_pending_load.return_value = False
    manager = _manager(backoff=1, partial_reuse=False, connector=connector)
    manager._alignment_forfeited_served_tokens = 0
    manager._alignment_forfeited_recomputed_tokens = 0
    manager._pending_preemption = {}
    manager.conversation_manager = None
    manager._waiter_snapshot_points = None
    for name in (
        "_allocated_draft_lens",
        "_retained_generation_allocations",
        "_inflight_draft_lens",
        "_fresh_pages_filled",
        "_disagg_receive_ready",
        "_allocation_ready",
    ):
        setattr(manager, name, {})
    manager._request_stats_enabled_ids = set()
    manager._on_allocation_stream = set()
    manager._keep_growth_block = False
    manager._defer_close_enabled = False
    manager._host_history_reservations = None
    manager._remove_kv_cache = lambda request_id: manager.kv_cache_map.pop(request_id, None)
    manager.kv_cache_type = None
    manager.enable_block_reuse = False
    manager._commit_branch_snapshots = False
    manager.block_reuse_policy = None
    manager.try_commit_blocks = Mock()
    return manager


@pytest.mark.parametrize(
    "unaligned_end, local_end, served_end, expected",
    [
        # 300 reusable tokens align down to 256; the 44 forfeited tokens are
        # counted as served or recomputed by how far the connector serves.
        (300, 256, 512, (44, 0)),
        (300, 256, 256, (0, 44)),
        (300, 256, 276, (20, 24)),
        (256, 256, 512, (0, 0)),
    ],
    ids=["served", "recomputed", "partly_served", "on_a_boundary"],
)
def test_alignment_forfeit_is_split_by_what_the_connector_served(
    unaligned_end: int,
    local_end: int,
    served_end: int,
    expected: tuple[int, int],
) -> None:
    manager = _forfeit_manager()
    kv_cache = SimpleNamespace(_get_num_reusable_tokens_before_alignment=lambda: unaligned_end)
    request = SimpleNamespace(py_request_id=7)

    manager._record_alignment_forfeit(request, kv_cache, local_end, served_end)
    manager._settle_alignment_forfeit(request)

    assert manager._take_alignment_forfeit() == expected
    # Taking the counts resets them.
    assert manager._take_alignment_forfeit() == (0, 0)


def test_alignment_forfeit_of_a_failed_offer_counts_only_its_retry() -> None:
    """A failed load's served tokens are not counted; its local retry counts them as recomputed."""
    manager = _forfeit_manager()
    kv_cache = SimpleNamespace(
        _get_num_reusable_tokens_before_alignment=lambda: 383,
        is_active=True,
        resize=lambda *args, **kwargs: True,
        enable_swa_scratch_reuse=True,
    )
    request = SimpleNamespace(
        py_request_id=7,
        is_dummy_request=False,
        context_remaining_length=0,
        context_current_position=383,
    )
    manager.kv_cache_map = {7: kv_cache}
    batch = SimpleNamespace(context_requests=[request])

    # 383 tokens align down to 256 and the connector offers the 127 past it.
    manager._record_alignment_forfeit(request, kv_cache, 256, 512)
    assert manager._take_alignment_forfeit() == (0, 0)

    # The load fails: the request is released before any forward and retried locally.
    manager.free_resources(request)
    assert manager._take_alignment_forfeit() == (0, 0)
    manager.kv_cache_map = {7: kv_cache}
    manager._record_alignment_forfeit(request, kv_cache, 256, 256)
    manager.update_context_resources(batch)

    assert manager._take_alignment_forfeit() == (0, 127)
