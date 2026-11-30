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
"""GUARANTEED_NO_EVICT on KVCacheManagerV2.

An admitted request reserves the pages it needs to finish, and a new request is
admitted only while every admitted reservation still fits on the GPU. Tests that
build a manager without `__init__` set the ledger state they use.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor._util import _honours_guaranteed_no_evict
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    CompletionCapacityError,
    KVCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, KvCacheConfig, SchedulerConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    SsmLayerConfig,
)

# --- Which configurations run the policy -------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "scheduler_config, honoured",
    [
        # The default policy is GUARANTEED_NO_EVICT, but only an explicit setting counts.
        (SchedulerConfig(), False),
        (
            SchedulerConfig(capacity_scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT),
            True,
        ),
    ],
    ids=["default", "explicit"],
)
def test_only_an_explicit_policy_is_honoured(
    scheduler_config: SchedulerConfig | None, honoured: bool
) -> None:
    assert _honours_guaranteed_no_evict(scheduler_config) is honoured


def _blocker_manager(**overrides: object) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    fields = dict(
        _guaranteed_no_evict=True,
        _can_evict=False,
        _only_remote_below_gpu=False,
        is_draft=False,
        is_estimating_kv_cache=False,
        max_beam_width=1,
        mapping=SimpleNamespace(pp_size=1),
        max_seq_len=64,
        max_attention_window_vec=[None],
        kv_cache_manager_py_config=SimpleNamespace(
            layers=[AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=256)])]
        ),
    )
    fields.update(overrides)
    for name, value in fields.items():
        setattr(manager, name, value)
    return manager


_RECURRENT_LAYERS = SimpleNamespace(
    layers=[SsmLayerConfig(layer_id=1, buffers=[BufferConfig(role="ssm_state", size=256)])]
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides, applies",
    [
        ({}, True),
        # A window that covers max_seq_len behaves as full attention.
        (dict(max_attention_window_vec=[64]), True),
        (dict(max_attention_window_vec=[16]), False),
        (dict(max_beam_width=2), False),
        (dict(mapping=SimpleNamespace(pp_size=2)), False),
    ],
    ids=["full_attention", "window_covers_max_seq_len", "sliding_window", "beam", "pp"],
)
def test_completion_layout_blocker(overrides: dict, applies: bool) -> None:
    """Checked before the tiers are sized, so a fallback keeps its host tier."""
    assert (_blocker_manager(**overrides)._completion_layout_blocker() is None) is applies


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides, applies",
    [
        ({}, True),
        (dict(_can_evict=True), False),
        (dict(kv_cache_manager_py_config=_RECURRENT_LAYERS), False),
    ],
    ids=["full_attention", "lower_cache_tier", "recurrent_layer"],
)
def test_completion_reservation_blocker(overrides: dict, applies: bool) -> None:
    assert (_blocker_manager(**overrides)._completion_reservation_blocker() is None) is applies


# --- The ledger ----------------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "available, capacities, limits, candidate_limit, expected",
    [
        ([7], [8, 0], {1: 6}, 3, True),
        ([6], [8, 0], {1: 6}, 3, False),
        ([4], [20, 0], {1: 6}, 3, True),
        ([3], [8, 8], {1: 6, 2: 3}, 3, False),
        ([5], [8, 8], {1: 6, 2: 3}, 3, True),
        ([100, 6], [8, 0], {1: 6}, 3, False),
    ],
)
def test_completion_reservation_counts_unallocated_pages_in_every_pool(
    available: list[int],
    capacities: list[int],
    limits: dict[int, int],
    candidate_limit: int,
    expected: bool,
) -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_completion = True
    manager._completion_limits = dict(limits)
    manager._completion_dummy_limits = {}
    manager._completion_pool_counts = {i: 1 for i in range(len(available))}
    manager.kv_cache_map = {
        i + 1: Mock(capacity=capacity, num_blocks=(capacity + 3) // 4)
        for i, capacity in enumerate(capacities)
    }
    manager._get_storage_statistics = Mock(
        return_value=[SimpleNamespace(available=count) for count in available]
    )

    assert manager._can_reserve_completion(2, candidate_limit) is expected
    # Checking admission neither consumes a reservation nor touches a cache.
    assert manager._completion_limits == limits
    for cache in manager.kv_cache_map.values():
        cache.resize.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("enable_block_reuse", [False, True])
@pytest.mark.parametrize("ledger_tokens_per_block, expected_blocks", [(4, 10), (16, 3)])
def test_generation_limit_counts_pool_variants_and_speculative_padding(
    enable_block_reuse: bool, ledger_tokens_per_block: int, expected_blocks: int
) -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_completion = True
    manager._completion_capacity = None
    manager._ledger_tokens_per_block = ledger_tokens_per_block
    manager.max_seq_len = 32
    manager._generation_kv_capacity_headroom = 7  # 1 extra KV + 5 draft + 1 base token
    manager.enable_block_reuse = enable_block_reuse
    request = Mock(max_new_tokens=20)

    # Clamp to the model sequence length, then add the maximum generation lead: 32 + 7 tokens.
    limit = manager._completion_limit(manager._generation_completion_end(request, 24))
    assert limit == expected_blocks + int(enable_block_reuse)

    manager._completion_limits = {}
    manager._completion_dummy_limits = {}
    manager._completion_pool_counts = {0: 2}
    manager.kv_cache_map = {1: Mock(capacity=0, num_blocks=0)}
    stats = SimpleNamespace(available=2 * limit - 1)
    manager._get_storage_statistics = Mock(return_value=[stats])
    assert not manager._can_reserve_completion(1, limit)
    stats.available = 2 * limit
    assert manager._can_reserve_completion(1, limit)


@pytest.mark.cpu_only
def test_admission_leaves_a_padding_forwards_pending_step() -> None:
    """A generation padding request's next step is reserved like an admitted bound."""
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_completion = True
    manager._completion_limits = {}
    # The padding cache holds one block and its generation step reaches a second.
    manager._completion_dummy_limits = {99: 2}
    manager._completion_pool_counts = {0: 1}
    manager.kv_cache_map = {99: Mock(num_blocks=1), 7: Mock(num_blocks=0)}
    manager._get_storage_statistics = Mock(return_value=[SimpleNamespace(available=4)])

    assert not manager._can_reserve_completion(7, 4)
    assert manager._can_reserve_completion(7, 3)


def _context_reservation_manager(available: int) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_completion = True
    manager._completion_capacity = None
    manager._completion_dummy_ids = set()
    manager._ledger_tokens_per_block = 4
    manager.num_extra_kv_tokens = 0
    manager._has_cp_helix = False
    manager.max_seq_len = 64
    manager._generation_kv_capacity_headroom = 1
    manager.enable_block_reuse = False
    manager.is_draft = False
    manager._completion_limits = {}
    manager._completion_dummy_limits = {}
    manager._completion_pool_counts = {0: 1}
    manager.kv_cache_map = {7: Mock(num_blocks=0)}
    manager._get_storage_statistics = Mock(return_value=[SimpleNamespace(available=available)])
    manager.kv_connector_manager = None
    return manager


def _first_chunk(**overrides: object) -> SimpleNamespace:
    fields = dict(
        py_request_id=7,
        prompt_len=16,
        max_new_tokens=4,
        is_context_only_request=True,
        is_finished=False,
        is_first_context_chunk=True,
        is_dummy=False,
        is_generation_only_request=False,
        is_disagg_generation_init_state=False,
        py_connector_allocation_reported=False,
    )
    fields.update(overrides)
    fields.setdefault("request_id", fields["py_request_id"])
    return SimpleNamespace(**fields)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "is_context_only_request, expected_limit", [(True, 5), (False, 6)], ids=["context_only", "full"]
)
def test_context_reservation_records_a_bound_once_it_fits(
    is_context_only_request: bool, expected_limit: int
) -> None:
    # 16 prompt tokens + 1 base token in 4-token blocks: 5 blocks; a full request
    # also reserves its 4 output tokens: 6 blocks.
    manager = _context_reservation_manager(available=expected_limit)
    request = _first_chunk(is_context_only_request=is_context_only_request)

    assert manager.reserve_context_completion(request)
    assert manager._completion_limits == {7: expected_limit}
    # A recorded bound is not checked again on later passes.
    manager._get_storage_statistics.return_value = [SimpleNamespace(available=0)]
    assert manager.reserve_context_completion(request)


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_context_only_request", [True, False])
def test_helix_context_reservation_sizes_off_the_full_prompt(
    is_context_only_request: bool,
) -> None:
    """Under helix CP `prompt_len` is this rank's slice; the CP-scaled ledger needs the full prompt."""
    manager = _context_reservation_manager(available=100)
    manager._has_cp_helix = True
    manager._ledger_tokens_per_block = 8  # 4 tokens per block on each of 2 CP ranks
    request = _first_chunk(
        prompt_len=8,
        total_input_len_cp=16,
        is_context_only_request=is_context_only_request,
    )

    assert manager.reserve_context_completion(request)
    # Sizing off the 8-token slice would reserve only 2 ledger blocks.
    assert manager._completion_limits == {7: 3}
    assert manager._completion_blocks_required(request) == 3


@pytest.mark.cpu_only
def test_completion_bound_covers_a_prompt_longer_than_max_seq_len() -> None:
    """A lowered max_seq_len caps the output, never the prompt the cache must still hold."""
    manager = _context_reservation_manager(available=100)
    manager.max_seq_len = 32
    request = _first_chunk(prompt_len=40, max_new_tokens=8, is_context_only_request=False)

    # 40 prompt tokens + 1 lead; capping at max_seq_len would count only 9 blocks.
    assert manager._completion_blocks_required(request) == 11


@pytest.mark.cpu_only
def test_a_request_whose_speculative_headroom_cannot_fit_is_rejected() -> None:
    """The headroom counts at arrival, so the reservation is never truncated to fit."""
    manager = _context_reservation_manager(available=100)
    manager._completion_capacity = 4
    manager._generation_kv_capacity_headroom = 6  # 1 extra KV token + 5 draft tokens
    request = _first_chunk(prompt_len=10, max_new_tokens=3, is_context_only_request=False)

    # 10 + 3 + 6 tokens need five 4-token blocks; four are idle.
    with pytest.raises(CompletionCapacityError):
        manager.validate_completion_capacity(request)


@pytest.mark.cpu_only
def test_deferred_request_blocks_newcomers_but_not_admitted_work() -> None:
    manager = _context_reservation_manager(available=4)
    waiting = _first_chunk()
    later = _first_chunk(py_request_id=8, prompt_len=4)
    assert not manager.reserve_context_completion(waiting)
    assert manager._completion_limits == {}
    manager._get_storage_statistics.reset_mock()
    # A later newcomer waits behind the deferred request without being checked.
    assert not manager.reserve_context_completion(later)
    manager._get_storage_statistics.assert_not_called()
    # Admitted work keeps running.
    manager._completion_limits[9] = 3
    assert not manager.completion_admission_blocked(_first_chunk(py_request_id=9))
    manager.begin_completion_admission([waiting, later])
    assert manager.completion_admission_blocked(later)
    # The gate opens once the waiting request leaves.
    manager.begin_completion_admission([later])
    assert not manager.completion_admission_blocked(later)


@pytest.mark.cpu_only
def test_context_only_reservation_bound_covers_speculative_padding() -> None:
    manager = _context_reservation_manager(available=100)
    manager._completion_capacity = 40
    manager.num_extra_kv_tokens = 2
    # 14 + 2 padding + 1 headroom = 17 tokens: five 4-token blocks, not four.
    assert manager.reserve_context_completion(_first_chunk(prompt_len=14))
    assert manager._completion_limits == {7: 5}


@pytest.mark.cpu_only
def test_admission_rejects_a_request_whose_capacity_shrank_after_arrival() -> None:
    manager = _context_reservation_manager(available=100)
    manager._completion_capacity = 5
    request = _first_chunk(prompt_len=16)
    manager.validate_completion_capacity(request)
    # Padding allocations grow after arrival and take half the idle capacity.
    manager.kv_cache_map[99] = Mock(num_blocks=2)
    manager._completion_dummy_ids = {99}
    with pytest.raises(CompletionCapacityError, match="after padding allocations"):
        manager.reserve_context_completion(request)
    # A request that can never fit does not hold newcomers back.
    assert manager._completion_limits == {}
    assert manager._completion_waiter is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "request_overrides, released",
    [
        ({}, True),
        (dict(py_connector_allocation_reported=True), False),
        (dict(is_first_context_chunk=False), False),
    ],
    ids=["unconsumed", "reported_to_connector", "later_chunk"],
)
def test_unconsumed_context_reservation_is_returned(
    request_overrides: dict, released: bool
) -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_completion = True
    manager._completion_limits = {7: 5}

    manager._release_unconsumed_context_reservation(_first_chunk(**request_overrides))

    assert (7 not in manager._completion_limits) is released


# --- A real manager ------------------------------------------------------------------------------


_SMALL_POOL = dict(
    enable_block_reuse=False,
    max_gpu_total_bytes=128 << 10,
    max_util_for_resume=1.0,
)


def _real_manager(
    kv_cache_config: KvCacheConfig | None = None, **overrides: object
) -> KVCacheManagerV2:
    """A one-layer manager whose tiny GPU pool makes page pressure reachable."""
    if kv_cache_config is None:
        kv_cache_config = KvCacheConfig(**_SMALL_POOL)
    kwargs = dict(
        num_layers=1,
        num_kv_heads=8,
        head_dim=64,
        tokens_per_block=4,
        max_seq_len=65536,
        max_batch_size=4,
        max_num_tokens=4,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
        vocab_size=4096,
        guaranteed_no_evict=True,
    )
    kwargs.update(overrides)
    torch.cuda.init()
    return KVCacheManagerV2(kv_cache_config, CacheType.SELF, **kwargs)


def _request(request_id: int, prompt: int, output: int, state: LlmRequestState) -> LlmRequest:
    request = LlmRequest(
        request_id=request_id,
        max_new_tokens=output,
        input_tokens=[request_id] * prompt,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    request.state = state
    return request


def test_unsupported_layout_keeps_the_automatic_host_tier() -> None:
    """A windowed layout falls back to MAX_UTILIZATION, which needs the tier to spill to."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    manager = _real_manager(KvCacheConfig(**_SMALL_POOL, max_attention_window=[16]))
    try:
        assert not manager.reserves_completion
        assert manager.can_evict
    finally:
        manager.shutdown()


@pytest.mark.parametrize(
    "policy, host_cache_size, reserves, has_lower_tier",
    [
        # The automatic host tier only serves MAX_UTILIZATION, so the policy drops it.
        (True, None, True, False),
        (True, 0, True, False),
        # An explicit host tier keeps MAX_UTILIZATION.
        (True, 1 << 20, False, True),
        (False, None, False, True),
    ],
    ids=["policy", "policy_no_host_tier", "policy_explicit_host_tier", "max_utilization"],
)
def test_policy_replaces_the_automatic_host_tier(
    policy: bool, host_cache_size: int | None, reserves: bool, has_lower_tier: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    manager = _real_manager(
        KvCacheConfig(**_SMALL_POOL, host_cache_size=host_cache_size),
        guaranteed_no_evict=policy,
    )
    try:
        assert manager.reserves_completion is reserves
        assert manager.can_evict is has_lower_tier
        assert (manager.completion_capacity() is not None) is reserves
    finally:
        manager.shutdown()


def test_aggregated_admission_waits_instead_of_evicting() -> None:
    """A second long request waits while the first holds what it needs to finish."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    manager = _real_manager()
    try:
        total_blocks = manager.get_kv_cache_stats().max_num_blocks
        prompt_len = total_blocks // 3 * manager.tokens_per_block
        assert 2 * prompt_len < manager.max_seq_len
        first = _request(1, prompt_len, prompt_len, LlmRequestState.CONTEXT_INIT)
        second = _request(2, prompt_len, prompt_len, LlmRequestState.CONTEXT_INIT)
        short = _request(3, 4, 1, LlmRequestState.CONTEXT_INIT)

        # The scheduler prepares a first chunk's cache, then reserves its completion.
        for request in (first, second, short):
            assert manager.prepare_context(request)
        assert manager.reserve_context_completion(first)
        # Two prompts fit, but not both requests' output growth.
        assert not manager.reserve_context_completion(second)
        assert not manager.reserve_context_completion(short)
        assert set(manager._completion_limits) == {1}

        manager.free_resources(first)
        manager.begin_completion_admission([second, short])
        assert manager.reserve_context_completion(second)
        assert manager.reserve_context_completion(short)
        for request in (second, short):
            manager.free_resources(request)
        assert not manager._completion_limits
    finally:
        manager.shutdown()


@pytest.mark.parametrize("enable_block_reuse", [False, True])
def test_generation_server_progress_under_real_gpu_page_pressure(
    enable_block_reuse: bool,
) -> None:
    """Prompt-only admission could fill the pool before either request finishes."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    manager = _real_manager(
        KvCacheConfig(**{**_SMALL_POOL, "enable_block_reuse": enable_block_reuse}),
        is_disagg=True,
    )
    try:
        total_blocks = manager.get_kv_cache_stats().max_num_blocks
        prompt_len = total_blocks // 3 * manager.tokens_per_block
        assert 2 * prompt_len < manager.max_seq_len
        init = LlmRequestState.DISAGG_GENERATION_INIT
        first = _request(1, prompt_len, prompt_len, init)
        second = _request(2, prompt_len, prompt_len, init)
        short = _request(3, 4, 1, init)

        assert manager.prepare_disagg_gen_init(first)
        assert not manager.prepare_disagg_gen_init(second)
        assert 2 not in manager.kv_cache_map
        assert not manager.prepare_disagg_gen_init(short)
        first.state = LlmRequestState.GENERATION_IN_PROGRESS
        # The admitted request grows to completion without running out of pages.
        for _ in range(prompt_len):
            assert manager.try_allocate_generation(first)
        manager.free_resources(first)
        assert manager.prepare_disagg_gen_init(second)
        manager.free_resources(second)
        assert manager.prepare_disagg_gen_init(short)
        manager.free_resources(short)
        assert not manager._completion_limits
        assert manager.get_kv_cache_stats().free_num_blocks == total_blocks
    finally:
        manager.shutdown()


def test_padding_request_cannot_take_an_admitted_requests_growth() -> None:
    """A padding cache is refused when its next step needs a block an admitted bound holds."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    manager = _real_manager()
    try:
        tokens_per_block = manager.tokens_per_block
        idle = manager.completion_capacity()
        # Size the first request's completion to leave exactly one idle block.
        output = (
            (idle - 1) * tokens_per_block
            - manager._generation_kv_capacity_headroom
            - tokens_per_block
        )
        first = _request(1, tokens_per_block, output, LlmRequestState.CONTEXT_INIT)
        assert manager.prepare_context(first)
        assert manager.reserve_context_completion(first)
        assert manager._completion_limits == {1: idle - 1}

        # The dummy's generation step crosses into a second block.
        assert manager.add_dummy_requests([99], token_nums=[tokens_per_block], is_gen=True) is None
        assert 99 not in manager.kv_cache_map
        assert 99 not in manager._completion_dummy_limits
        assert manager.completion_capacity() == idle

        # A dummy whose step stays within the idle block is admitted.
        padding = manager.add_dummy_requests([99], token_nums=[tokens_per_block - 2], is_gen=True)
        assert padding is not None
        assert 99 in manager._completion_dummy_ids
        for request in (*padding, first):
            manager.free_resources(request)
        assert not manager._completion_limits
    finally:
        manager.shutdown()
