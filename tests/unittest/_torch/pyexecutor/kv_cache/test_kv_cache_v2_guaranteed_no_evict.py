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
from typing import cast
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    BlockReusePolicy,
    CompletionCapacityError,
    KVCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.llm_request import (
    ATTENTION_DP_DUMMY_REQUEST_ID,
    LlmRequest,
    LlmRequestState,
)
from tensorrt_llm._torch.pyexecutor.request_utils import merge_helix_requests
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.bindings import executor as trtllm
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, KvCacheConfig, SchedulerConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    SsmLayerConfig,
)
from tensorrt_llm.sampling_params import SamplingParams

# --- Which configurations run the policy -------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "explicit, separate_draft, encoder_decoder, expected",
    [
        # The default policy is GUARANTEED_NO_EVICT, but only an explicit setting counts.
        (False, False, False, False),
        (True, False, False, True),
        (True, True, False, False),
        (True, False, True, False),
    ],
    ids=["default", "explicit", "separate_draft", "encoder_decoder"],
)
def test_the_target_manager_gets_the_policy_only_where_it_holds(
    explicit: bool,
    separate_draft: bool,
    encoder_decoder: bool,
    expected: bool,
) -> None:
    """Pools the ledger does not reserve keep MAX_UTILIZATION."""
    from tensorrt_llm._torch.pyexecutor import _util

    creator = object.__new__(_util.KvCacheCreator)
    creator._llm_args = SimpleNamespace(
        scheduler_config=SchedulerConfig(
            capacity_scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT
        )
        if explicit
        else SchedulerConfig()
    )
    creator._should_create_separate_draft_kv_cache = lambda: separate_draft
    creator._is_encoder_decoder = lambda: encoder_decoder

    assert creator._target_guarantees_no_evict() is expected


def _attention_layer(sliding_window_size: int | None = None) -> AttentionLayerConfig:
    return AttentionLayerConfig(
        layer_id=0,
        buffers=[BufferConfig(role="key", size=256)],
        sliding_window_size=sliding_window_size,
    )


def _layers(*layers: object) -> SimpleNamespace:
    return SimpleNamespace(layers=list(layers))


def _blocker_manager(**overrides: object) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    fields = dict(
        _can_evict=False,
        _only_remote_below_gpu=False,
        _kv_pool_rebalance=False,
        max_beam_width=1,
        mapping=SimpleNamespace(pp_size=1),
        max_seq_len=64,
        kv_cache_manager_py_config=_layers(_attention_layer()),
    )
    fields.update(overrides)
    for name, value in fields.items():
        setattr(manager, name, value)
    return manager


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides, applies",
    [
        ({}, True),
        # Finished requests' reusable pages may still move to a lower tier.
        (dict(_can_evict=True), True),
        # A window that covers max_seq_len behaves as full attention.
        (dict(kv_cache_manager_py_config=_layers(_attention_layer(64))), True),
        # Also catches the windowed lifecycles a manager adds of its own.
        (dict(kv_cache_manager_py_config=_layers(_attention_layer(), _attention_layer(16))), False),
        (
            dict(
                kv_cache_manager_py_config=_layers(
                    SsmLayerConfig(layer_id=1, buffers=[BufferConfig(role="ssm_state", size=256)])
                )
            ),
            False,
        ),
        (dict(max_beam_width=2), False),
        (dict(mapping=SimpleNamespace(pp_size=2)), False),
        (dict(_kv_pool_rebalance=True), False),
    ],
    ids=[
        "full_attention",
        "lower_cache_tier",
        "window_covers_max_seq_len",
        "windowed_lifecycle",
        "recurrent_layer",
        "beam",
        "pp",
        "pool_rebalance",
    ],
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
    caches = {
        i + 1: Mock(capacity=capacity, num_blocks=(capacity + 3) // 4)
        for i, capacity in enumerate(capacities)
    }
    manager.kv_cache_map = caches
    manager._get_storage_statistics = Mock(
        return_value=[SimpleNamespace(available=count) for count in available]
    )

    assert manager._can_reserve_completion(2, candidate_limit) is expected
    # Checking admission neither consumes a reservation nor touches a cache.
    assert manager._completion_limits == limits
    for cache in caches.values():
        cache.resize.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("enable_block_reuse", [False, True])
@pytest.mark.parametrize("ledger_tokens_per_block, expected_blocks", [(4, 10), (16, 3)])
def test_generation_limit_counts_pool_variants_and_speculative_padding(
    enable_block_reuse: bool, ledger_tokens_per_block: int, expected_blocks: int
) -> None:
    manager = _context_reservation_manager(available=0)
    manager._ledger_tokens_per_block = ledger_tokens_per_block
    manager._engine_max_seq_len = 32
    manager._generation_kv_capacity_headroom = 7  # 1 extra KV + 5 draft + 1 base token
    manager.num_extra_kv_tokens = 1
    manager._disable_overlap_scheduler = True
    manager.enable_block_reuse = enable_block_reuse
    request = _first_chunk(prompt_len=24, max_new_tokens=20, is_context_only_request=False)

    # The engine limit plus one generation step covers 32 + 7 tokens.
    # A resumed cache already owns the private copy of its partial block.
    resident = 1 if enable_block_reuse else 0
    manager.kv_cache_map[7] = Mock(num_blocks=resident)
    manager._completion_pool_counts = {0: 2}
    stats = _storage(manager).return_value[0]
    stats.available = 2 * (expected_blocks - resident) - 1
    assert not manager.reserve_context_completion(request)
    stats.available += 1
    assert manager.reserve_context_completion(request)
    assert manager._completion_limits == {7: expected_blocks}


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


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "request_id, charged", [(ATTENTION_DP_DUMMY_REQUEST_ID, True), (99, False)]
)
def test_padding_is_admitted_with_no_bound_and_only_the_pad_dummy_takes_a_step(
    request_id: int, charged: bool
) -> None:
    manager = object.__new__(KVCacheManagerV2)
    # `_reserve_padding_forward` serves both ledgers; this one is GUARANTEED_NO_EVICT's.
    manager._reserves_completion = True
    manager._completion_limits = {}
    manager._completion_dummy_limits = {}
    manager._ledger_tokens_per_block = 4
    manager._generation_draft_slots = lambda req: 0
    # The pool is full, so a padding cache could fit only because no bound is admitted.
    manager._get_storage_statistics = Mock(return_value=[SimpleNamespace(available=0)])
    request = SimpleNamespace(py_request_id=request_id)

    assert manager._reserve_padding_forward(request, Mock(num_blocks=1, capacity=4), is_gen=True)
    assert manager._completion_dummy_limits == {request_id: 2 if charged else 1}


def _context_reservation_manager(available: int) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_completion = True
    manager._completion_capacity = None
    manager._completion_dummy_ids = set()
    manager._ledger_tokens_per_block = 4
    manager.num_extra_kv_tokens = 0
    manager._shared_draft_block_width = 0
    manager._has_cp_helix = False
    manager._engine_max_seq_len = 64
    manager._generation_kv_capacity_headroom = 1
    manager.enable_block_reuse = False
    manager._completion_limits = {}
    manager._completion_dummy_limits = {}
    manager._completion_pool_counts = {0: 1}
    manager.kv_cache_map = {7: Mock(num_blocks=0)}
    manager._get_storage_statistics = Mock(return_value=[SimpleNamespace(available=available)])
    return manager


def _storage(manager: KVCacheManagerV2) -> Mock:
    """The storage statistics stub `_context_reservation_manager` installs."""
    return cast(Mock, manager._get_storage_statistics)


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
    fields.setdefault("py_arrival_seq", fields["py_request_id"])
    return SimpleNamespace(**fields)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "is_context_only_request, expected_limit", [(True, 4), (False, 6)], ids=["context_only", "full"]
)
def test_context_reservation_records_a_bound_once_it_fits(
    is_context_only_request: bool, expected_limit: int
) -> None:
    # The 16-token prompt fills four blocks. Decoding adds four output tokens and one step.
    manager = _context_reservation_manager(available=expected_limit)
    manager._completion_capacity = expected_limit
    request = _first_chunk(is_context_only_request=is_context_only_request)

    assert manager.reserve_context_completion(request)
    assert manager._completion_limits == {7: expected_limit}
    # A recorded bound is not checked again on later passes.
    _storage(manager).return_value = [SimpleNamespace(available=0)]
    assert manager.reserve_context_completion(request)


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_context_only_request, expected_limit", [(True, 2), (False, 3)])
def test_helix_context_reservation_sizes_off_the_full_prompt(
    is_context_only_request: bool,
    expected_limit: int,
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
    # Sizing off the 8-token slice would reserve one block too few.
    assert manager._completion_limits == {7: expected_limit}


@pytest.mark.cpu_only
def test_helix_children_reserve_the_full_prompt_on_every_rank() -> None:
    """Each sequence of a helix n = 2 request holds only its rank's slice of the prompt.

    With CP=2 and 64-token pages, a 193-token prompt gives rank 0 128 tokens and
    rank 1 65. The 193 + 24 output tokens and one step of lead need two 128-token
    ledger blocks (one page on each rank) for the parent and the child alike;
    sizing off rank 1's slice would reserve one.
    """
    manager = _context_reservation_manager(available=100)
    manager._has_cp_helix = True
    manager._ledger_tokens_per_block = 128
    manager._engine_max_seq_len = 1024
    item = RequestQueueItem(
        id=1,
        request=trtllm.Request(
            input_token_ids=list(range(1, 194)),
            max_tokens=24,
            sampling_config=SamplingParams(temperature=1.0, top_k=64, n=2)._get_sampling_config(),
        ),
        child_req_ids=[2],
    )

    for cp_rank, local_prompt_len in ((0, 128), (1, 65)):
        parent, child = merge_helix_requests(
            [item],
            cp_rank=cp_rank,
            cp_size=2,
            tokens_per_block=64,
            exclude_last_generation_logits=False,
        )
        assert (parent.prompt_len, child.prompt_len) == (local_prompt_len, local_prompt_len)
        assert manager._completion_blocks_required(parent) == 2
        assert manager._completion_blocks_required(child) == 2


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "engine_max_seq_len, prompt_len, max_new_tokens, expected",
    [
        # The engine limit caps the output, never the prompt: 40 + 1 tokens.
        (32, 40, 8, 11),
        # A max_seq_len lowered to fit the pool does not cap it: 16 + 32 + 1 tokens.
        (64, 16, 32, 13),
    ],
    ids=["prompt_past_the_limit", "lowered_max_seq_len"],
)
def test_completion_end_follows_the_engine_sequence_limit(
    engine_max_seq_len: int, prompt_len: int, max_new_tokens: int, expected: int
) -> None:
    manager = _context_reservation_manager(available=100)
    manager._engine_max_seq_len = engine_max_seq_len
    manager.max_seq_len = 16
    request = _first_chunk(
        prompt_len=prompt_len, max_new_tokens=max_new_tokens, is_context_only_request=False
    )

    assert manager._completion_blocks_required(request) == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overlap, generation_only, expected_lead",
    [
        (False, False, 7),
        # The next step is allocated before this one's drafts are rewound.
        (True, False, 7 + 6),
        # Disaggregated admission adds placeholder drafts for the whole request.
        (False, True, 7 + 5),
    ],
    ids=["no_overlap", "overlap", "generation_only"],
)
def test_speculative_lead_covers_what_the_allocator_reaches(
    overlap: bool, generation_only: bool, expected_lead: int
) -> None:
    manager = _context_reservation_manager(available=100)
    manager._generation_kv_capacity_headroom = 7  # 1 extra KV + 5 draft + 1 base token
    manager.num_extra_kv_tokens = 1
    manager.max_total_draft_tokens = 5
    manager._disable_overlap_scheduler = not overlap
    request = _first_chunk(
        is_context_only_request=False, is_generation_only_request=generation_only
    )

    assert manager._completion_lead(request) == expected_lead


@pytest.mark.cpu_only
def test_a_request_whose_speculative_headroom_cannot_fit_is_rejected() -> None:
    """The headroom counts at arrival, so the reservation is never truncated to fit."""
    manager = _context_reservation_manager(available=100)
    manager._completion_capacity = 4
    manager._generation_kv_capacity_headroom = 6  # 1 extra KV token + 5 draft tokens
    manager.num_extra_kv_tokens = 1
    manager._disable_overlap_scheduler = True
    request = _first_chunk(prompt_len=10, max_new_tokens=3, is_context_only_request=False)

    # 10 + 3 + 6 tokens need five 4-token blocks; four are idle.
    with pytest.raises(CompletionCapacityError):
        manager.validate_completion_capacity(request)


@pytest.mark.cpu_only
def test_a_waiting_request_holds_back_only_later_arrivals() -> None:
    manager = _context_reservation_manager(available=3)
    waiting = _first_chunk(py_request_id=7)
    later = _first_chunk(py_request_id=8, prompt_len=4)
    assert not manager.reserve_context_completion(waiting)
    assert manager._completion_limits == {}
    _storage(manager).reset_mock()
    # A later arrival waits behind it without being checked.
    assert not manager.reserve_context_completion(later)
    _storage(manager).assert_not_called()
    # Admitted work keeps running.
    manager._completion_limits[9] = 3
    assert not manager.completion_admission_blocked(_first_chunk(py_request_id=9))
    # Freeing the waiting request opens the gate.
    manager._release_completion_waiter(waiting)
    assert not manager.completion_admission_blocked(later)


@pytest.mark.cpu_only
def test_an_older_request_skipped_once_is_admitted_before_a_newer_waiter() -> None:
    """The gate follows arrival order, so a pass that skipped an older request cannot starve it."""
    manager = _context_reservation_manager(available=3)
    older = _first_chunk(py_request_id=1)
    newer = _first_chunk(py_request_id=2)
    manager.kv_cache_map = {1: Mock(num_blocks=0), 2: Mock(num_blocks=0)}
    # A pass that never reached the older request leaves the newer one waiting.
    assert not manager.reserve_context_completion(newer)
    assert not manager.completion_admission_blocked(older)
    # The older request takes over the gate once it fails as well.
    assert not manager.reserve_context_completion(older)
    assert manager.completion_admission_blocked(newer)
    _storage(manager).return_value = [SimpleNamespace(available=4)]
    assert manager.reserve_context_completion(older)
    assert manager._completion_limits == {1: 4}


@pytest.mark.cpu_only
def test_a_held_back_generation_request_gives_back_its_cache() -> None:
    """Its matched prefix would otherwise pin pages the waiting request needs."""
    manager = _context_reservation_manager(available=4)
    manager._completion_waiter, manager._completion_waiter_seq = 1, 1
    manager.free_resources = Mock()
    request = _first_chunk(
        py_request_id=7,
        is_first_context_chunk=False,
        is_disagg_generation_init_state=True,
        is_context_only_request=False,
    )

    assert not manager.prepare_disagg_gen_init(request)
    manager.free_resources.assert_called_once_with(request)


@pytest.mark.cpu_only
def test_context_only_reservation_bound_covers_speculative_padding() -> None:
    manager = _context_reservation_manager(available=5)
    manager._generation_kv_capacity_headroom = 7
    manager.num_extra_kv_tokens = 2
    # Two padding tokens take the 15-token prompt into the fifth block.
    assert manager.reserve_context_completion(_first_chunk(prompt_len=15))
    assert manager._completion_limits == {7: 5}


@pytest.mark.cpu_only
def test_admission_rejects_a_request_whose_capacity_shrank_after_arrival() -> None:
    manager = _context_reservation_manager(available=100)
    manager._completion_capacity = 5
    request = _first_chunk(prompt_len=16)
    manager.validate_completion_capacity(request)
    # A CUDA graph padding cache created after arrival persists and takes part
    # of the idle capacity; the transient attention DP dummy does not count.
    manager.kv_cache_map[0] = Mock(num_blocks=3)
    manager._completion_dummy_ids = {0}
    manager.validate_completion_capacity(request)
    manager.kv_cache_map[99] = Mock(num_blocks=2)
    manager._completion_dummy_ids = {0, 99}
    with pytest.raises(CompletionCapacityError, match="are idle"):
        manager.reserve_context_completion(request)
    # A request that can never fit does not hold newcomers back.
    assert manager._completion_limits == {}
    assert manager._completion_waiter is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "headroom, extra_tokens, helix, expected_blocks",
    [(1, 0, False, 1), (1, 0, True, 1), (7, 1, False, 5)],
    ids=["plain", "helix", "speculative"],
)
def test_attention_dp_keeps_room_for_its_pad_dummy(
    headroom: int, extra_tokens: int, helix: bool, expected_blocks: int
) -> None:
    manager = _context_reservation_manager(available=5)
    manager._generation_kv_capacity_headroom = headroom
    manager.num_extra_kv_tokens = extra_tokens
    manager._has_cp_helix = helix
    # Prompt, extra KV, drafts, and the next step with its drafts, in 4-token blocks.
    assert manager._adp_dummy_completion_blocks() == expected_blocks

    manager._generation_kv_capacity_headroom = 1
    manager.num_extra_kv_tokens = 0
    manager._has_cp_helix = False
    manager._completion_capacity = 10
    manager._completion_adp_dummy_blocks = 2
    assert manager.completion_capacity() == 8
    # A four-block prompt leaves only one block for the two-block dummy.
    assert not manager.reserve_context_completion(_first_chunk(prompt_len=16))
    # A live dummy's pages are already taken and counted once.
    manager._completion_waiter = None
    manager.kv_cache_map[0] = Mock(num_blocks=2)
    manager._completion_dummy_ids = {0}
    manager._completion_dummy_limits = {0: 2}
    assert manager.completion_capacity() == 8
    assert manager.reserve_context_completion(_first_chunk(prompt_len=16))


@pytest.mark.cpu_only
def test_context_only_budget_at_the_pool_boundary() -> None:
    manager = _context_reservation_manager(available=100)
    manager._host_history_capacity_blocks = None
    manager._completion_capacity = 4
    assert manager.kv_block_budget_applies()
    assert manager.get_request_kv_block_budget(_first_chunk(prompt_len=16)) == (4, 4)
    assert manager.get_request_kv_block_budget(_first_chunk(prompt_len=17)) == (5, 4)


@pytest.mark.cpu_only
@pytest.mark.parametrize("reserves_completion", [False, True])
def test_growth_blocks_are_not_kept_under_the_policy(reserves_completion: bool) -> None:
    """Kept slack is outside the completion bound, so the policy turns it off."""
    manager = object.__new__(KVCacheManagerV2)
    manager.is_draft = False
    manager._has_cp_helix = False
    manager.mapping = Mapping()
    manager._reserves_completion = reserves_completion

    manager.keep_growth_blocks()

    assert manager._keep_growth_block is not reserves_completion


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
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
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


@pytest.mark.parametrize(
    "policy, host_cache_size, max_attention_window, reserves, has_lower_tier",
    [
        # The policy keeps the automatic host tier, where reusable pages can go.
        (True, None, None, True, True),
        (True, 0, None, True, False),
        (True, 1 << 20, None, True, True),
        # A windowed layout falls back to MAX_UTILIZATION.
        (True, None, [16], False, True),
        (False, None, None, False, True),
    ],
    ids=["policy", "no_host_tier", "explicit_host_tier", "windowed_fallback", "max_utilization"],
)
def test_policy_keeps_the_host_tier(
    policy: bool,
    host_cache_size: int | None,
    max_attention_window: list[int] | None,
    reserves: bool,
    has_lower_tier: bool,
) -> None:
    manager = _real_manager(
        KvCacheConfig(
            **_SMALL_POOL,
            host_cache_size=host_cache_size,
            max_attention_window=max_attention_window,
        ),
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

        # Rolling back the waiting request's admission for this pass keeps newer arrivals behind it.
        manager.free_resources(second)
        assert not manager.reserve_context_completion(short)
        # Once it leaves for good, the gate opens for the later one.
        assert manager.prepare_context(second)
        second.state = LlmRequestState.GENERATION_COMPLETE
        manager.free_resources(second)
        assert manager.reserve_context_completion(short)
        for request in (first, short):
            manager.free_resources(request)
        assert not manager._completion_limits
    finally:
        manager.shutdown()


@pytest.mark.parametrize("enable_block_reuse", [False, True])
def test_generation_server_progress_under_real_gpu_page_pressure(
    enable_block_reuse: bool,
) -> None:
    """Prompt-only admission could fill the pool before either request finishes."""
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
        assert manager._completion_limits == {1: 2 * (prompt_len // manager.tokens_per_block) + 1}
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
    """A CUDA graph padding cache is charged its own pages, and refused when they need a block a bound holds."""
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

        # Pages that cross into a second block do not fit beside the bound.
        assert (
            manager.add_dummy_requests([99], token_nums=[tokens_per_block + 1], is_gen=True) is None
        )
        assert 99 not in manager.kv_cache_map
        assert 99 not in manager._completion_dummy_limits
        assert manager.completion_capacity() == idle

        # One page fits the idle block; the scheduler grows no CUDA graph padding request, so no step is charged.
        padding = manager.add_dummy_requests([99], token_nums=[tokens_per_block], is_gen=True)
        assert padding is not None
        assert 99 in manager._completion_dummy_ids
        for request in (*padding, first):
            manager.free_resources(request)
        assert not manager._completion_limits
    finally:
        manager.shutdown()


@pytest.mark.parametrize("leftover, admitted", [(0, False), (1, True)])
def test_graph_padding_leaves_the_attention_dp_dummy_its_room(
    leftover: int, admitted: bool
) -> None:
    """Graph padding fits only beside the room kept for the attention DP pad dummy."""
    manager = _real_manager()
    try:
        tokens_per_block = manager.tokens_per_block
        manager._completion_adp_dummy_blocks = 1
        idle = manager.completion_capacity()
        # Leave `leftover` blocks beside the bound and the dummy's room.
        output = (
            (idle - leftover) * tokens_per_block
            - manager._generation_kv_capacity_headroom
            - tokens_per_block
        )
        first = _request(1, tokens_per_block, output, LlmRequestState.CONTEXT_INIT)
        assert manager.prepare_context(first)
        assert manager.reserve_context_completion(first)

        padding = manager.add_dummy_requests([99], token_nums=[tokens_per_block - 2], is_gen=True)
        assert (padding is not None) is admitted
        if not admitted:
            assert 99 not in manager.kv_cache_map
            assert 99 not in manager._completion_dummy_limits
            assert manager.completion_capacity() == idle
        for request in (*(padding or ()), first):
            manager.free_resources(request)
    finally:
        manager.shutdown()


def test_admitted_work_leaves_padding_under_the_resume_watermark() -> None:
    """A padding cache the ledger admits is not refused by max_util_for_resume."""
    manager = _real_manager(
        KvCacheConfig(**{**_SMALL_POOL, "max_util_for_resume": 0.5}), is_disagg=True
    )
    try:
        tokens_per_block = manager.tokens_per_block
        idle = manager.completion_capacity()
        assert idle <= manager.get_kv_cache_stats().max_num_blocks // 2
        # A bound one block short of the idle capacity: prompt, output and lead.
        output = (idle - 1) * tokens_per_block - tokens_per_block - 1
        first = _request(1, tokens_per_block, output, LlmRequestState.DISAGG_GENERATION_INIT)
        assert manager.prepare_disagg_gen_init(first)
        assert manager._completion_limits == {1: idle - 1}
        first.state = LlmRequestState.GENERATION_IN_PROGRESS
        for _ in range(output):
            assert manager.try_allocate_generation(first)

        padding = manager.add_dummy_requests([99], token_nums=[1], is_gen=True)
        assert padding is not None
        for request in (*padding, first):
            manager.free_resources(request)
    finally:
        manager.shutdown()


@pytest.mark.cpu_only
@pytest.mark.parametrize("reserves_completion", [False, True])
def test_committed_receive_cancellation_drops_the_bound_only_under_the_policy(
    reserves_completion: bool,
) -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_completion = reserves_completion
    manager._completion_limits = {7: 5}

    manager.release_cancelled_completion_bound(_first_chunk())

    assert manager._completion_limits == ({} if reserves_completion else {7: 5})


@pytest.mark.cpu_only
@pytest.mark.parametrize("has_cache", [True, False], ids=["matched_prefix", "no_cache"])
def test_refused_generation_init_frees_its_cache_and_waits(has_cache: bool) -> None:
    """A gen-init request whose resume is refused frees what it matched and holds newer arrivals."""
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_completion = True
    manager._disagg_completion_pool_counts = {}
    manager._completion_waiter = None
    manager._completion_waiter_seq = None
    manager.enable_block_reuse = True
    manager.kv_cache_map = {7: Mock()} if has_cache else {}
    manager.validate_completion_capacity = Mock()
    manager.prepare_context_cache = Mock(return_value=None)
    manager.free_resources = Mock()
    request = _first_chunk(is_disagg_generation_init_state=True)

    assert not manager._prepare_disagg_gen_init_cache(request)

    assert manager.free_resources.call_count == int(has_cache)
    assert manager._completion_waiter == 7


@pytest.mark.cpu_only
def test_refused_generation_init_resize_frees_instead_of_suspending() -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_completion = True
    manager._completion_waiter = None
    manager._completion_waiter_seq = None
    kv_cache = Mock()
    manager.kv_cache_map = {7: kv_cache}
    manager.free_resources = Mock()

    assert manager._release_failed_disagg_init(_first_chunk())

    manager.free_resources.assert_called_once()
    kv_cache.suspend.assert_not_called()
    assert manager._completion_waiter == 7


@pytest.mark.cpu_only
def test_queued_completion_gate_rejection_defers_deadlock_victim_selection() -> None:
    """A queued GUARANTEED_NO_EVICT rejection that still owns the completion
    admission gate defers deadlock victim selection so a younger request waiting
    on that gate survives and runs once terminal cleanup releases it, while
    ordinary failed newcomers holding neither cache nor gate do not freeze
    stall detection."""
    manager = _context_reservation_manager(available=9)
    manager._completion_capacity = 10
    manager.tokens_per_block = 4
    manager.max_beam_width = 1
    manager.kv_cache_map = {}
    manager.kv_connector_manager = None
    manager.conversation_manager = None
    manager.is_draft = False
    manager._pending_preemption = {}
    manager._waiter_snapshot_points = None
    manager._allocated_draft_lens = {}
    manager._retained_generation_allocations = {}
    manager._inflight_draft_lens = {}
    manager._disagg_completion_limits = {}
    manager._keep_growth_block = False
    manager._request_stats_enabled_ids = set()
    manager._fresh_pages_filled = {}
    manager._disagg_receive_ready = {}
    manager._on_allocation_stream = set()
    manager._allocation_ready = {}
    manager._host_history_reservations = None
    manager.impl = SimpleNamespace(cache_tier_list=[0], any_remote_level_failed=False)
    manager._remove_kv_cache = lambda rid: manager.kv_cache_map.pop(rid, None)

    resumable: dict[int, bool] = {}

    def prepare_context(req: LlmRequest, reuse_limit: int | None = None) -> bool:
        if not resumable.get(req.py_request_id, True):
            return False
        manager.kv_cache_map.setdefault(
            req.py_request_id, Mock(num_blocks=0, capacity=0, is_active=True)
        )
        return True

    manager.prepare_context = prepare_context
    manager.resize_context = lambda req, n: True
    manager.try_allocate_draft_context = lambda req, n: True
    manager.has_pending_preemption = lambda: False
    manager.can_share_inflight_prefix = False
    manager.enable_partial_reuse = True
    manager.enable_joint_kv_cache_reuse = False
    manager.block_reuse_policy = BlockReusePolicy.PER_REQUEST
    manager._can_evict = False
    manager._only_remote_below_gpu = False
    manager.probe_first_new_block_key = lambda req: None
    manager.context_reuse_claim_limit = lambda req: None
    manager.context_replay_tokens = lambda req: None
    manager.is_vswa = False
    manager.reuse_match_backoff = 0
    manager.probe_context_reuse = lambda req: None
    manager.probe_connector_prefix = lambda req: None

    scheduler = KVCacheV2Scheduler(
        max_batch_size=8,
        max_num_tokens=1000,
        kv_cache_manager=manager,
        scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
        ctx_chunk_config=(None, 4),
    )
    scheduler._DEADLOCK_STALL_ITERS = 3

    # req1 needs ceil((32 + 7 + 1) / 4) = 10 blocks (> 9 available, <= 10 capacity);
    # req2 needs ceil((8 + 3 + 1) / 4) = 3 blocks and waits behind req1's gate.
    req1 = _request(1, 32, 7, LlmRequestState.CONTEXT_INIT)
    req2 = _request(2, 8, 3, LlmRequestState.CONTEXT_INIT)

    for expected_stall in (1, 2):
        out = scheduler.schedule_request([req1, req2], set())
        assert out.context_requests == []
        assert out.failed_requests == []
        assert scheduler._stalled_schedules == expected_stall
        assert manager._completion_waiter == 1

    # Threshold pass: a live padding cache shrinks completion_capacity() 10 -> 9.
    # req1 raises CompletionCapacityError and drops its KV cache, but still owns
    # _completion_waiter until terminal cleanup finishes it.
    manager._completion_dummy_ids.add(99)
    manager.kv_cache_map[99] = Mock(num_blocks=1)
    out = scheduler.schedule_request([req1, req2], set())
    assert out.context_requests == []
    assert out.failed_requests == []
    assert scheduler._stalled_schedules == 2
    assert 1 not in manager.kv_cache_map
    assert manager._completion_waiter == 1
    [(failed, _)] = scheduler.take_lost_kv_requests()
    assert failed is req1

    # Terminal executor cleanup marks req1 finished and calls real free_resources,
    # releasing the gate so req2 runs on the next pass.
    req1.state = LlmRequestState.GENERATION_COMPLETE
    manager.free_resources(req1)
    assert manager._completion_waiter is None
    out = scheduler.schedule_request([req2], set())
    assert out.context_requests == [req2]
    assert out.failed_requests == []
    assert scheduler._stalled_schedules == 0

    # Ordinary failed newcomers holding neither cache nor gate must not freeze
    # deadlock recovery for an unrelated stalled holder.
    stalled = _request(3, 8, 3, LlmRequestState.CONTEXT_INIT)
    stalled.context_chunk_size = 4
    stalled.move_to_next_context_chunk()
    manager.kv_cache_map[3] = Mock(num_blocks=1, capacity=4, is_active=True)
    resumable[3] = False
    for pass_idx in range(3):
        newcomer = _request(10 + pass_idx, 36, 4, LlmRequestState.CONTEXT_INIT)
        out = scheduler.schedule_request([stalled, newcomer], set())
        assert newcomer.py_request_id not in manager.kv_cache_map
        assert manager._completion_waiter is None
        [(failed, _)] = scheduler.take_lost_kv_requests()
        assert failed is newcomer
        if pass_idx < 2:
            assert out.failed_requests == []
            assert scheduler._stalled_schedules == pass_idx + 1
        else:
            assert out.failed_requests == [stalled]
