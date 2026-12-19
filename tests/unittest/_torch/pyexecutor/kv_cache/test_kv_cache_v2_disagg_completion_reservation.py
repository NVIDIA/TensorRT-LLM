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
"""Disaggregated completion reservation in KVCacheManagerV2.

With no eviction tier and a KV connector whose worker declares
`requires_completion_reservation`, `kv_cache_config.enable_disagg_completion_reservation` set,
or the model's opt-in (`RuntimeHooks.disagg_gen_completion_reservation`), a full-attention
disaggregated server reserves the pages an admitted request still needs to finish: a decode
request its output growth, a connector prefill its remaining prompt. A new request is admitted
only if the reservation of every admitted request still fits. Without an opt-in the server keeps
its existing admission.

Tests that build a manager without `__init__` assign both reservation dicts whenever they
assign either, so each test owns its reservation state.
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    GEN_COMPLETION_RESERVATION_ENV,
    KVCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.math_utils import ceil_div
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    SsmLayerConfig,
)


class _ConnectorDouble:
    """The KV connector surface the manager touches on the paths these tests take.

    It never offers a prefix and holds no load, so freeing a request only resets state.
    `declares` is what the worker sets `requires_completion_reservation` to.
    """

    def __init__(self, declares: object = True, capacity_only: bool = False) -> None:
        self.prefix_reservations_enabled = False
        self.capacity_only = capacity_only
        self.admission_query_capable = False
        self.requires_completion_reservation = declares is True and not capacity_only
        self.requires_block_aligned_reuse = False
        self.drops_reuse_match_backoff = False
        self.reports_failed_loads = False

    def release_unstarted_prefix_loads(self, request: LlmRequest) -> None:
        pass

    def has_pending_load(self, request: LlmRequest) -> bool:
        return False

    def release_prefix_reservation(self, request: LlmRequest) -> None:
        pass

    def reset_request_state(self, request: LlmRequest) -> None:
        pass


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
    manager._reserves_disagg_completion = True
    manager.max_total_draft_tokens = 0
    manager._shared_draft_block_width = 0
    manager._disagg_completion_limits = dict(limits)
    manager._completion_dummy_limits = {}
    manager._disagg_completion_pool_counts = {i: 1 for i in range(len(available))}
    manager.kv_cache_map = {
        i + 1: Mock(capacity=capacity, num_blocks=(capacity + 3) // 4)
        for i, capacity in enumerate(capacities)
    }
    manager._get_storage_statistics = Mock(
        return_value=[SimpleNamespace(available=count) for count in available]
    )

    assert manager._can_reserve_disagg_completion(2, candidate_limit) is expected
    # Checking admission neither consumes a reservation nor touches a cache.
    assert manager._disagg_completion_limits == limits
    for cache in manager.kv_cache_map.values():
        cache.resize.assert_not_called()


@pytest.mark.cpu_only
def test_completion_reservation_rejects_a_bound_whose_cache_is_gone() -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_disagg_completion = True
    manager.max_total_draft_tokens = 0
    manager._shared_draft_block_width = 0
    manager._disagg_completion_limits = {1: 100, 2: 3}
    manager._completion_dummy_limits = {}
    manager._disagg_completion_pool_counts = {0: 1}
    manager.kv_cache_map = {2: Mock(num_blocks=0)}
    manager._get_storage_statistics = Mock(return_value=[SimpleNamespace(available=3)])

    with pytest.raises(AssertionError, match="request 1 outlived its KV cache"):
        manager._can_reserve_disagg_completion(2, 3)


@pytest.mark.cpu_only
@pytest.mark.parametrize("enable_block_reuse", [False, True])
@pytest.mark.parametrize("ledger_tokens_per_block, expected_blocks", [(4, 10), (16, 3)])
def test_generation_limit_counts_pool_variants_and_speculative_padding(
    enable_block_reuse: bool, ledger_tokens_per_block: int, expected_blocks: int
) -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_disagg_completion = True
    manager.max_total_draft_tokens = 0
    manager._shared_draft_block_width = 0
    manager._ledger_tokens_per_block = ledger_tokens_per_block
    manager.max_seq_len = 32
    manager._generation_kv_capacity_headroom = 7  # 1 extra KV + 5 draft + 1 base token
    manager.enable_block_reuse = enable_block_reuse
    manager.num_extra_kv_tokens = 0
    manager.is_draft = False
    request = SimpleNamespace(
        max_new_tokens=20, py_draft_tokens=[], is_generation_only_request=True
    )

    # Clamp to the model sequence length, then add the maximum generation lead:
    # 32 + 7 = 39 tokens. The first decode, at 24 + 1 tokens, needs fewer.
    limit = manager._disagg_generation_limit(request, 24)
    assert limit == expected_blocks + int(enable_block_reuse)

    manager._disagg_completion_limits = {}
    manager._completion_dummy_limits = {}
    manager._disagg_completion_pool_counts = {0: 2}
    manager.kv_cache_map = {1: Mock(capacity=0, num_blocks=0)}
    stats = SimpleNamespace(available=2 * limit - 1)
    manager._get_storage_statistics = Mock(return_value=[stats])
    assert not manager._can_reserve_disagg_completion(1, limit)
    stats.available = 2 * limit
    assert manager._can_reserve_disagg_completion(1, limit)


@pytest.mark.cpu_only
def test_admission_leaves_a_padding_forwards_pending_step() -> None:
    """A generation dummy's next scheduled step is reserved like an admitted bound."""
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_disagg_completion = True
    manager.max_total_draft_tokens = 0
    manager._shared_draft_block_width = 0
    manager._disagg_completion_limits = {}
    # The dummy holds one block and its generation step reaches a second.
    manager._completion_dummy_limits = {99: 2}
    manager._disagg_completion_pool_counts = {0: 1}
    manager.kv_cache_map = {99: Mock(num_blocks=1), 7: Mock(num_blocks=0)}
    manager._get_storage_statistics = Mock(return_value=[SimpleNamespace(available=4)])

    assert not manager._can_reserve_disagg_completion(7, 4)
    assert manager._can_reserve_disagg_completion(7, 3)


def _context_reservation_manager(available: int) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_disagg_completion = True
    manager.max_total_draft_tokens = 0
    manager._kv_reserve_draft_tokens = 0
    manager._shared_draft_block_width = 0
    manager._ledger_tokens_per_block = 4
    manager.num_extra_kv_tokens = 0
    manager._has_cp_helix = False
    manager.max_seq_len = 64
    manager._generation_kv_capacity_headroom = 1
    manager.enable_block_reuse = False
    manager.is_draft = False
    manager._disagg_completion_limits = {}
    manager._completion_dummy_limits = {}
    manager._disagg_completion_pool_counts = {0: 1}
    manager.kv_cache_map = {7: Mock(num_blocks=0)}
    manager._get_storage_statistics = Mock(return_value=[SimpleNamespace(available=available)])
    manager.kv_connector_manager = _ConnectorDouble()
    return manager


def _first_chunk(**overrides: object) -> SimpleNamespace:
    fields = dict(
        py_request_id=7,
        prompt_len=16,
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
    # `LLM.generate_async` limits a context-only request to one new token.
    fields.setdefault("max_new_tokens", 1 if fields["is_context_only_request"] else 4)
    return SimpleNamespace(**fields)


@pytest.mark.cpu_only
def test_context_reservation_records_a_bound_once_it_fits() -> None:
    # 16 prompt tokens in 4-token blocks: 4 blocks. A context-only request takes
    # no generation lead.
    manager = _context_reservation_manager(available=5)
    request = _first_chunk()

    assert manager.reserve_context_completion(request)
    assert manager._disagg_completion_limits == {7: 4}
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
    # 16 prompt tokens in 8-token ledger blocks, plus for a full request the
    # output and its 1-token lead (21 tokens); sizing off the 8-token slice
    # would reserve one block fewer.
    expected = 2 if is_context_only_request else 3
    assert manager._disagg_completion_limits == {7: expected}
    assert manager._completion_blocks_required(request) == (2 if is_context_only_request else 3)


@pytest.mark.cpu_only
def test_completion_bound_covers_a_prompt_longer_than_max_seq_len() -> None:
    """A lowered max_seq_len caps the output, never the prompt the cache must still hold."""
    manager = _context_reservation_manager(available=100)
    manager.max_seq_len = 32
    request = _first_chunk(prompt_len=40, max_new_tokens=8, is_context_only_request=False)

    # 40 prompt tokens and the first decode's token in 4-token ledger blocks; capping at
    # max_seq_len would count only 8.
    assert manager._completion_blocks_required(request) == 11
    # Arrival validation and the generation-init bound size off the same end.
    assert manager._disagg_generation_limit(request, 40) == manager._disagg_completion_limit(40)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "draft_tokens, disabled, is_draft, required",
    [
        # 13 prompt + 1 output tokens fit 4 blocks, but generation init holds
        # 13 + 3 carried + 1 extra = 17 and the first decode grows it by 1 + 3 to 21.
        ([1, 2, 3], False, False, 6),
        # Above a drafter's cutoff a request carries no drafts, but it is widened to the
        # configured 3 once concurrency falls, so it is charged that width: 14 + 1 + 3.
        ([], False, False, 5),
        (None, False, False, 5),
        # Speculation is off for this request for good: 14 + 1 for the first decode.
        ([], True, False, 4),
        (None, True, False, 4),
        # Carried drafts still count when speculation is off: 17 + 1 + 3.
        ([1, 2, 3], True, False, 6),
        # A draft manager is never widened to the target's configured width.
        ([], False, True, 4),
    ],
    ids=[
        "full_width",
        "no_drafts_above_cutoff",
        "drafts_unset_above_cutoff",
        "no_drafts_disabled",
        "drafts_unset_disabled",
        "carried_drafts_disabled",
        "draft_manager",
    ],
)
def test_gen_init_completion_covers_its_draft_width(
    draft_tokens: list[int] | None, disabled: bool, is_draft: bool, required: int
) -> None:
    """The first decode's growth on top of generation init counts, and nothing more.

    A request that may still speculate is charged the configured width, since its
    generation resize will need it. One whose speculation is off for good is charged
    only the drafts it carries, so a request whose resize and completion fit is admitted.
    """
    manager = _context_reservation_manager(available=100)
    manager._disagg_completion_capacity = 4
    manager._completion_dummy_ids = set()
    manager.max_total_draft_tokens = 3
    manager.num_extra_kv_tokens = 1
    manager.is_draft = is_draft
    request = _first_chunk(
        is_context_only_request=False,
        prompt_len=13,
        max_new_tokens=1,
        py_draft_tokens=draft_tokens,
        py_disable_speculative_decoding=disabled,
    )
    assert manager._completion_blocks_required(request) == required
    if required > 4:
        with pytest.raises(ValueError, match="after retained padding allocations"):
            manager.validate_completion_capacity(request)
    else:
        manager.validate_completion_capacity(request)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "draft_tokens, disabled, admitted",
    [
        # Generation init holds 56 + 4 = 60 slots; the first decode asks for 65.
        ([1, 2, 3, 4], False, False),
        # Init holds 56; the first decode asks for 56 + 1 + 4 = 61.
        ([], False, True),
        # Speculation off for good: init 56, first decode 57.
        ([], True, True),
    ],
    ids=["carried_drafts", "empty_drafts", "disabled"],
)
def test_gen_init_completion_covers_the_first_decode(
    draft_tokens: list[int], disabled: bool, admitted: bool
) -> None:
    """Admission charges what generation init holds plus the first decode's growth.

    Two 32-slot blocks, a 56-token prompt and 4 output tokens: only the carried-draft
    case needs a third block, at its first decode rather than at generation init.
    """
    manager = _context_reservation_manager(available=100)
    manager._ledger_tokens_per_block = 32
    manager._disagg_completion_capacity = 2
    manager._completion_dummy_ids = set()
    manager.max_total_draft_tokens = 4
    request = _first_chunk(
        is_context_only_request=False,
        prompt_len=56,
        max_new_tokens=4,
        py_draft_tokens=draft_tokens,
        py_disable_speculative_decoding=disabled,
        is_disagg_generation_transmission_complete=True,
        context_phase_params=SimpleNamespace(draft_tokens=None),
    )
    # The capacities the allocation paths ask for: generation init's resize target,
    # then the first decode's growth from it.
    init_capacity = request.prompt_len + len(draft_tokens) + manager._kv_alloc_extra_tokens
    first_decode = manager._required_gen_capacity(request, init_capacity)
    fits = -(-first_decode // 32) <= 2
    assert fits is admitted
    if admitted:
        manager.validate_completion_capacity(request)
    else:
        with pytest.raises(ValueError, match="after retained padding allocations"):
            manager.validate_completion_capacity(request)


def _first_decode_manager(available: int, capacity: int) -> KVCacheManagerV2:
    """32-slot blocks, four draft slots and three extra KV slots per request."""
    manager = _context_reservation_manager(available=available)
    manager._ledger_tokens_per_block = 32
    manager._disagg_completion_capacity = capacity
    manager._completion_dummy_ids = set()
    manager.max_total_draft_tokens = 4
    manager.num_extra_kv_tokens = 3
    return manager


def _carried_draft_gen_init(request_id: int, max_new_tokens: int) -> SimpleNamespace:
    """A 53-token prompt with four carried drafts: init holds 60 slots, a first decode 65."""
    return _first_chunk(
        py_request_id=request_id,
        is_context_only_request=False,
        is_generation_only_request=True,
        prompt_len=53,
        max_new_tokens=max_new_tokens,
        py_draft_tokens=[1, 2, 3, 4],
        py_beam_width=1,
    )


@pytest.mark.cpu_only
def test_gen_init_bound_reserves_the_first_decode() -> None:
    """The recorded bound, not only the capacity check, covers the first decode.

    With two output tokens and an 8-slot headroom the output end reaches 63
    slots, two blocks, while the first decode needs 65, three. Two such bounds
    of two blocks would both fit in four blocks and leave neither its third.
    """
    manager = _first_decode_manager(available=4, capacity=4)
    manager._generation_kv_capacity_headroom = 8
    manager.kv_cache_map = {7: Mock(num_blocks=0), 8: Mock(num_blocks=0)}
    first, second = _carried_draft_gen_init(7, 2), _carried_draft_gen_init(8, 2)
    assert manager._disagg_completion_limit(manager._generation_completion_end(first, 53)) == 2

    limit = manager._disagg_generation_limit(first, 53)
    assert limit == 3
    assert manager._can_reserve_disagg_completion(7, limit)
    manager._disagg_completion_limits[7] = limit
    # The second waits until the first's third block is free again.
    assert not manager._can_reserve_disagg_completion(
        8, manager._disagg_generation_limit(second, 53)
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "max_new_tokens, closes_out, helix, admitted",
    [
        (1, True, False, True),
        (2, True, False, False),
        (1, False, False, False),
        (1, True, True, True),
        (2, True, True, False),
    ],
    ids=["ends_on_first_token", "decodes", "no_close_out", "helix_ends", "helix_decodes"],
)
def test_request_ended_by_its_transferred_token_is_not_charged_a_decode(
    max_new_tokens: int, closes_out: bool, helix: bool, admitted: bool
) -> None:
    """Only a request the executor finishes on its first token skips the decode charge.

    Two 32-slot blocks hold its 60-slot generation init but not a 65-slot first
    decode. One output token ends the request at the close-out, before any decode;
    a second needs the decode, and so does any request where the close-out does
    not run (no transceiver, or a connector that moves KV). Under Helix the
    close-out still applies the output limit, so the same split holds; the
    rank's prompt slice is half the full 53-token prompt the ledger sizes off.
    """
    manager = _first_decode_manager(available=100, capacity=2)
    manager.set_first_token_close_out(closes_out)
    request = _carried_draft_gen_init(7, max_new_tokens)
    if helix:
        manager._has_cp_helix = True
        request.total_input_len_cp = request.prompt_len
        request.prompt_len = 27
    if admitted:
        manager.validate_completion_capacity(request)
        assert manager._completion_blocks_required(request) == 2
        assert manager._disagg_generation_limit(request, 53) == 2
    else:
        with pytest.raises(ValueError, match="after retained padding allocations"):
            manager.validate_completion_capacity(request)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "max_new_tokens, second_fits", [(1, True), (2, False)], ids=["ends_on_first_token", "decodes"]
)
def test_request_ended_by_its_transferred_token_reserves_no_generation_lead(
    max_new_tokens: int, second_fits: bool
) -> None:
    """A request finished at the close-out reserves only its generation init.

    Two idle 32-slot blocks, no drafts and no block reuse: each 32-token prompt
    inits into one block. One output token ends the request before any decode,
    so its bound is that block and a second such request fits beside it. With a
    second output token the generation lead counts, the bound is two blocks and
    the second request waits.
    """
    manager = _context_reservation_manager(available=2)
    manager._ledger_tokens_per_block = 32
    manager._disagg_completion_capacity = 2
    manager._completion_dummy_ids = set()
    manager._generation_kv_capacity_headroom = 1
    manager.kv_cache_map = {7: Mock(num_blocks=0), 8: Mock(num_blocks=0)}
    manager.set_first_token_close_out(True)
    first, second = (
        _first_chunk(
            py_request_id=request_id,
            prompt_len=32,
            max_new_tokens=max_new_tokens,
            is_context_only_request=False,
            is_generation_only_request=True,
            py_draft_tokens=[],
            py_beam_width=1,
        )
        for request_id in (7, 8)
    )

    limit = manager._disagg_generation_limit(first, 32)
    assert limit == (1 if second_fits else 2)
    assert manager._can_reserve_disagg_completion(7, limit)
    manager._disagg_completion_limits[7] = limit
    assert (
        manager._can_reserve_disagg_completion(8, manager._disagg_generation_limit(second, 32))
        is second_fits
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "is_context_only_request, max_new_tokens, second_fits",
    [(True, 1, True), (True, 2, False), (False, 2, False)],
    ids=["context_only", "context_only_direct_api_limit", "decodes"],
)
def test_context_only_request_reserves_no_generation_lead(
    is_context_only_request: bool, max_new_tokens: int, second_fits: bool
) -> None:
    """A context-only request limited to one token reserves its prompt, not a generation lead.

    Two idle 32-slot blocks, no drafts and no block reuse: each 32-token prompt
    prefills into one block. A context-only request limited to one new token,
    as `LLM.generate_async` sets it, hands off after prefill and never decodes
    here, so two of them fit side by side. `GenerationExecutor.generate_async`
    keeps an explicit limit of two, and a scheduling pass can then grow the
    cache to 33 slots before the handoff, so that request is sized like a full
    request with two output tokens: two blocks, and the second waits.
    """
    manager = _context_reservation_manager(available=2)
    manager._ledger_tokens_per_block = 32
    manager._disagg_completion_capacity = 2
    manager._completion_dummy_ids = set()
    manager._generation_kv_capacity_headroom = 1
    manager.kv_cache_map = {7: Mock(num_blocks=0), 8: Mock(num_blocks=0)}
    first, second = (
        _first_chunk(
            py_request_id=request_id,
            prompt_len=32,
            max_new_tokens=max_new_tokens,
            is_context_only_request=is_context_only_request,
        )
        for request_id in (7, 8)
    )

    # Arrival validation also counts the step past the prompt.
    assert manager._completion_blocks_required(first) == (1 if second_fits else 2)
    assert manager.reserve_context_completion(first)
    assert manager._disagg_completion_limits == {7: 1 if second_fits else 2}
    assert manager.reserve_context_completion(second) is second_fits


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "prompt_len, max_new_tokens, steps_past_final_token, admitted",
    [
        (31, 2, 0, True),
        (31, 2, 1, False),
        (32, 2, 0, False),
        (32, 1, 0, True),
        (32, 1, 1, False),
    ],
    ids=[
        "last_token_unwritten",
        "speculative_or_pp_step_past",
        "first_decode_needs_slot_33",
        "finishes_in_prefill",
        "step_past_prefill_needs_slot_33",
    ],
)
def test_last_sampled_token_is_charged_only_where_a_step_can_follow_it(
    prompt_len: int, max_new_tokens: int, steps_past_final_token: int, admitted: bool
) -> None:
    """A 31-token prompt with two outputs holds 32 tokens: prefill supplies the first output.

    Its last sampled token is never written to the cache, so it fits the one 32-slot
    block left after padding, with or without the overlap scheduler: the executor marks a
    request whose pending decode reaches its output limit, so no pass follows that decode.
    Speculation, whose steps can accept drafts past that check, and pipeline parallelism
    can schedule a pass that writes it, so the request needs a second block and is
    rejected. A 32-token prompt's sole decode needs slot 33 either way. With one new token
    the final prefill samples it, so no decode runs and the prompt alone fits, unless a
    step past that token can still be scheduled.
    """
    manager = _context_reservation_manager(available=1)
    manager._ledger_tokens_per_block = 32
    manager._disagg_completion_capacity = 1
    manager._completion_dummy_ids = set()
    manager._steps_past_final_token = steps_past_final_token
    request = _first_chunk(
        prompt_len=prompt_len, max_new_tokens=max_new_tokens, is_context_only_request=False
    )

    assert manager._completion_blocks_required(request) == (1 if admitted else 2)
    if admitted:
        manager.validate_completion_capacity(request)
        assert manager.reserve_context_completion(request)
        assert manager._disagg_completion_limits == {7: 1}
    else:
        with pytest.raises(ValueError, match="after retained padding allocations"):
            manager.validate_completion_capacity(request)


@pytest.mark.cpu_only
def test_generation_only_request_with_one_token_keeps_its_first_decode() -> None:
    """A generation-only request receives its first token from the context server.

    Without the transferred-token close-out it still takes a decode step, so a
    32-token prompt limited to one new token needs slot 33 even where no step
    can follow its final token.
    """
    manager = _context_reservation_manager(available=1)
    manager._ledger_tokens_per_block = 32
    manager._steps_past_final_token = 0
    request = _first_chunk(
        prompt_len=32,
        max_new_tokens=1,
        is_context_only_request=False,
        is_generation_only_request=True,
        py_draft_tokens=[],
        py_beam_width=1,
    )

    assert manager._completion_blocks_required(request) == 2
    manager.set_first_token_close_out(True)
    assert manager._completion_blocks_required(request) == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "is_context_only_request, schedules_before_results, required",
    [(True, False, 1), (True, True, 2), (False, False, 3)],
    ids=["context_only_no_overlap", "context_only_overlap", "decodes"],
)
def test_context_only_request_is_charged_only_the_work_before_its_handoff(
    is_context_only_request: bool, schedules_before_results: bool, required: int
) -> None:
    """A context-only request with a 64-token limit is not charged its output horizon.

    `GenerationExecutor.generate_async` keeps the limit. The context server hands the
    KV off after the final prefill, so a 32-token prompt needs one 32-slot page, and
    with the overlap scheduler at most one more decode step, a second page. Two usable
    pages admit it either way. A request that decodes its 64 tokens here still needs
    a third page and is rejected.
    """
    manager = _context_reservation_manager(available=2)
    manager.max_seq_len = 128
    manager._ledger_tokens_per_block = 32
    manager._disagg_completion_capacity = 2
    manager._completion_dummy_ids = set()
    manager._schedules_before_results = schedules_before_results
    manager._steps_past_final_token = 0
    request = _first_chunk(
        prompt_len=32, max_new_tokens=64, is_context_only_request=is_context_only_request
    )

    assert manager._completion_blocks_required(request) == required
    if required <= 2:
        manager.validate_completion_capacity(request)
        assert manager.reserve_context_completion(request)
        assert manager._disagg_completion_limits == {7: required}
    else:
        with pytest.raises(ValueError, match="after retained padding allocations"):
            manager.validate_completion_capacity(request)


@pytest.mark.cpu_only
def test_cancelled_receive_returns_only_its_unused_headroom() -> None:
    """A cancelled generation receive keeps its destination page and returns the rest of its bound.

    One page is held and seven are free, so the cancelled request's eight-page bound leaves no
    room and a two-page request waits. The transceiver releases that bound when the receive is
    cancelled: the held page and the free-page count are unchanged, only the seven unallocated
    pages return, and the waiting request fits.
    """
    manager = _context_reservation_manager(available=7)
    cancelled = Mock(num_blocks=1)
    manager.kv_cache_map = {5: cancelled}
    manager._disagg_completion_limits = {5: 8}
    assert not manager._can_reserve_disagg_completion(9, 2)

    manager.release_disagg_completion_reservation(SimpleNamespace(py_request_id=5))

    assert manager.kv_cache_map == {5: cancelled}
    assert cancelled.num_blocks == 1
    assert manager._get_storage_statistics()[0].available == 7
    assert manager._disagg_completion_limits == {}
    assert manager._can_reserve_disagg_completion(9, 2)


@pytest.mark.cpu_only
def test_helix_padding_step_is_sized_in_ledger_blocks() -> None:
    """Under helix CP a generation dummy's step is counted in CP-scaled ledger blocks."""
    manager = _context_reservation_manager(available=1)
    manager._has_cp_helix = True
    manager.tokens_per_block = 4
    manager._ledger_tokens_per_block = 8  # 4 tokens per block on each of 2 CP ranks
    manager._generation_draft_slots = lambda req: 0
    kv_cache = Mock(num_blocks=0, capacity=5)
    manager.kv_cache_map[99] = kv_cache

    # The step reaches 6 ledger tokens: one 8-token ledger block, which fits beside the
    # single free block; counting 4-token physical blocks would reserve two and refuse it.
    assert manager._reserve_padding_forward(
        SimpleNamespace(py_request_id=99), kv_cache, is_gen=True
    )
    assert manager._completion_dummy_limits == {99: 1}


@pytest.mark.cpu_only
def test_context_reservation_defers_without_recording() -> None:
    manager = _context_reservation_manager(available=3)

    assert not manager.reserve_context_completion(_first_chunk())
    assert manager._disagg_completion_limits == {}


@pytest.mark.cpu_only
@pytest.mark.parametrize("overrides", [dict(is_first_context_chunk=False), dict(is_dummy=True)])
def test_context_reservation_skips_non_admission_work(overrides: dict[str, object]) -> None:
    manager = _context_reservation_manager(available=0)
    assert manager.reserve_context_completion(_first_chunk(**overrides))
    manager._get_storage_statistics.assert_not_called()


@pytest.mark.cpu_only
def test_reservation_disabled_with_an_empty_ledger() -> None:
    manager = _context_reservation_manager(available=0)
    manager._reserves_disagg_completion = False
    assert manager.reserve_context_completion(_first_chunk())
    manager._get_storage_statistics.assert_not_called()


@pytest.mark.cpu_only
def test_deferred_request_blocks_newcomers_but_not_admitted_decode() -> None:
    manager = _context_reservation_manager(available=3)
    waiting = _first_chunk()
    later = _first_chunk(py_request_id=8, prompt_len=4)
    assert not manager.reserve_context_completion(waiting)
    manager._get_storage_statistics.reset_mock()
    assert not manager.reserve_context_completion(later)
    manager._get_storage_statistics.assert_not_called()
    manager._disagg_completion_limits[9] = 3
    assert not manager.completion_admission_blocked(_first_chunk(py_request_id=9))
    manager.begin_completion_admission([waiting, later])
    assert manager.completion_admission_blocked(later)
    manager.begin_completion_admission([later])
    assert not manager.completion_admission_blocked(later)


@pytest.mark.cpu_only
def test_local_full_request_reserves_its_decode_growth() -> None:
    manager = _context_reservation_manager(available=6)
    manager.kv_connector_manager = None
    assert manager.reserve_context_completion(_first_chunk(is_context_only_request=False))
    assert manager._disagg_completion_limits == {7: 6}


@pytest.mark.cpu_only
def test_conservative_headroom_is_capped_at_idle_capacity() -> None:
    manager = _context_reservation_manager(available=4)
    manager._disagg_completion_capacity = 4
    manager._completion_dummy_ids = set()
    # Four prompt blocks plus the copy-on-write tail would be five.
    manager.enable_block_reuse = True
    assert manager.reserve_context_completion(_first_chunk())
    assert manager._disagg_completion_limits == {7: 4}


@pytest.mark.cpu_only
def test_context_only_completion_counts_speculative_padding() -> None:
    manager = _context_reservation_manager(available=100)
    manager._disagg_completion_capacity = 4
    manager._completion_dummy_ids = set()
    manager.num_extra_kv_tokens = 2
    # The padded allocation of 16 + 2 tokens needs a fifth block.
    with pytest.raises(ValueError, match="after retained padding allocations"):
        manager.validate_completion_capacity(_first_chunk(prompt_len=16))
    manager.validate_completion_capacity(_first_chunk(prompt_len=14))


@pytest.mark.cpu_only
def test_context_only_reservation_bound_covers_speculative_padding() -> None:
    manager = _context_reservation_manager(available=100)
    manager._disagg_completion_capacity = 40
    manager._completion_dummy_ids = set()
    manager.num_extra_kv_tokens = 2
    # 15 + 2 padding = 17 tokens: five 4-token blocks, not four.
    assert manager.reserve_context_completion(_first_chunk(prompt_len=15))
    assert manager._disagg_completion_limits == {7: 5}


@pytest.mark.cpu_only
def test_admission_revalidates_capacity_that_shrank_after_arrival() -> None:
    manager = _context_reservation_manager(available=100)
    manager._disagg_completion_capacity = 4
    manager._completion_dummy_ids = set()
    request = _first_chunk(prompt_len=16)
    manager.validate_completion_capacity(request)
    # Padding allocations grow after arrival and take half the idle capacity.
    manager.kv_cache_map[99] = Mock(num_blocks=2)
    manager._completion_dummy_ids = {99}
    with pytest.raises(ValueError, match="after retained padding allocations"):
        manager.reserve_context_completion(request)
    assert manager._disagg_completion_limits == {}
    assert manager._completion_waiter is None


@pytest.mark.cpu_only
def test_gen_init_revalidates_capacity_that_shrank_after_arrival() -> None:
    manager = _context_reservation_manager(available=100)
    manager._disagg_completion_capacity = 4
    manager._completion_dummy_ids = set()
    manager.prepare_context_cache = Mock(return_value=None)
    # The mocked preparation allocates nothing, so request 7 holds no cache.
    del manager.kv_cache_map[7]
    request = _first_chunk(is_context_only_request=False, prompt_len=8, max_new_tokens=4)

    # 12 tokens need 3 of the 4 blocks, so preparation goes ahead.
    assert manager._prepare_disagg_gen_init_cache(request) is False
    manager.prepare_context_cache.assert_called_once_with(request)

    # Padding allocations then take half the idle capacity: reject, do not retry.
    manager.prepare_context_cache.reset_mock()
    manager.kv_cache_map[99] = Mock(num_blocks=2)
    manager._completion_dummy_ids = {99}
    with pytest.raises(ValueError, match="after retained padding allocations"):
        manager._prepare_disagg_gen_init_cache(request)
    manager.prepare_context_cache.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "request_overrides, released",
    [
        ({}, True),
        (dict(py_connector_allocation_reported=True), False),
        (dict(is_first_context_chunk=False), False),
        # A reverted disaggregated generation-init admission, before its transfer.
        (dict(is_disagg_generation_init_state=True), True),
        # A generation-init request that reused a prefix has a nonzero cursor.
        (dict(is_disagg_generation_init_state=True, is_first_context_chunk=False), True),
    ],
    ids=["unconsumed", "reported", "later_chunk", "gen_init", "gen_init_reused"],
)
def test_unconsumed_context_reservation_is_returned(
    request_overrides: dict, released: bool
) -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_disagg_completion = True
    manager.max_total_draft_tokens = 0
    manager._shared_draft_block_width = 0
    manager._disagg_completion_limits = {7: 5}
    manager._disagg_completion_pool_counts = {0: 1}

    manager._release_unconsumed_context_reservation(_first_chunk(**request_overrides))

    assert (7 not in manager._disagg_completion_limits) is released


@pytest.mark.cpu_only
@pytest.mark.parametrize("first_chunk", [True, False])
def test_failed_first_chunk_resize_releases_its_bound(first_chunk: bool) -> None:
    """A first chunk that cannot grow is suspended and returns its bound with it."""
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_disagg_completion = True
    manager.max_total_draft_tokens = 0
    manager._shared_draft_block_width = 0
    manager._disagg_completion_limits = {7: 5}
    manager._disagg_completion_pool_counts = {0: 1}
    kv_cache = Mock(capacity=0, resize=Mock(return_value=False))
    manager.kv_cache_map = {7: kv_cache}
    manager._has_cp_helix = False
    manager.is_disagg = True
    manager.num_extra_kv_tokens = 0
    manager.is_draft = False
    manager.kv_connector_manager = _ConnectorDouble()
    request = SimpleNamespace(
        py_request_id=7,
        is_disagg_generation_init_state=False,
        is_dummy_request=False,
        context_current_position=0,
        is_first_context_chunk=first_chunk,
        py_connector_allocation_reported=False,
    )

    assert not KVCacheManagerV2.resize_context(manager, request, 4)

    kv_cache.resize.assert_called_once_with(4)
    if first_chunk:
        kv_cache.suspend.assert_called_once_with()
        assert 7 not in manager._disagg_completion_limits
    else:
        kv_cache.suspend.assert_not_called()
        assert manager._disagg_completion_limits == {7: 5}


@pytest.mark.cpu_only
@pytest.mark.parametrize("reported", [False, True])
def test_revert_without_capacity_growth_returns_an_unconsumed_bound(reported: bool) -> None:
    """The release comes before every early return of `revert_allocate_context`.

    A first chunk whose resize grew no capacity keeps its cache, but an unconsumed bound must
    still go back so that the next admission checks it again.
    """
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_disagg_completion = True
    manager.max_total_draft_tokens = 0
    manager._shared_draft_block_width = 0
    manager._disagg_completion_limits = {7: 5}
    manager._disagg_completion_pool_counts = {0: 1}
    manager.is_draft = False
    manager.kv_connector_manager = _ConnectorDouble()
    request = _first_chunk(py_connector_allocation_reported=reported, py_ctx_pre_resize_cap=None)

    assert manager.revert_allocate_context(request)

    assert (7 in manager._disagg_completion_limits) is reported


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "is_draft, reported, released",
    [(False, False, True), (False, True, False), (True, False, False)],
    ids=["unconsumed", "reported", "draft_manager"],
)
def test_unexecuted_first_chunk_returns_its_bound(
    is_draft: bool, reported: bool, released: bool
) -> None:
    """A scheduled first chunk whose forward did not run must not hold headroom while it waits."""
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_disagg_completion = True
    manager._disagg_completion_limits = {7: 5}
    manager.is_draft = is_draft
    manager.kv_cache_map = {}
    request = _first_chunk(
        py_connector_allocation_reported=reported,
        py_ctx_pre_resize_cap=None,
        py_draft_ctx_pre_resize_cap=None,
    )

    manager.revert_unexecuted_context_chunk(request)

    assert (7 not in manager._disagg_completion_limits) is released


@pytest.mark.cpu_only
@pytest.mark.parametrize("reservable", [True, False], ids=["resize_fails", "bound_unavailable"])
def test_gen_init_failure_drops_and_rewinds_the_matched_prefix(reservable: bool) -> None:
    """Suspension cannot reclaim a matched prefix without a lower tier, so drop it.

    Dropping also rewinds the cursor that matching settled on the freed prefix, so
    a retry that matches less still starts as a first chunk.
    """
    manager = _context_reservation_manager(available=100 if reservable else 0)
    manager._disagg_completion_capacity = 100
    manager._completion_dummy_ids = set()
    manager._completion_waiter = None
    manager.prepare_context_cache = Mock(return_value=0)
    manager.free_resources = Mock()
    manager.drop_context_allocation = Mock()
    kv_cache = Mock(num_blocks=0, capacity=0, resize=Mock(return_value=False))
    manager.kv_cache_map = {7: kv_cache}
    request = _first_chunk(
        is_context_only_request=False,
        prompt_len=8,
        max_new_tokens=4,
        is_disagg_generation_init_state=True,
        is_first_context_chunk=False,
        py_draft_tokens=None,
    )

    assert manager._prepare_disagg_gen_init_cache(request) is False

    manager.drop_context_allocation.assert_called_once_with(request)
    manager.free_resources.assert_not_called()
    kv_cache.suspend.assert_not_called()
    assert manager._disagg_completion_limits == {}
    if reservable:
        kv_cache.resize.assert_called_once()
    else:
        kv_cache.resize.assert_not_called()
        assert manager._completion_waiter == 7


@pytest.mark.cpu_only
def test_waiting_gen_init_without_reuse_allocates_nothing() -> None:
    """Without block reuse the bound is exact before allocation, so a refused
    gen-init request waits without a create / free cycle on every pass."""
    manager = _context_reservation_manager(available=0)
    manager._disagg_completion_capacity = 100
    manager._completion_dummy_ids = set()
    manager._completion_waiter = None
    manager.kv_cache_map = {}
    manager.prepare_context_cache = Mock(return_value=0)
    manager.drop_context_allocation = Mock()
    request = _first_chunk(
        is_context_only_request=False,
        prompt_len=8,
        max_new_tokens=4,
        is_disagg_generation_init_state=True,
        is_first_context_chunk=False,
        py_draft_tokens=None,
    )

    for _ in range(2):
        assert manager._prepare_disagg_gen_init_cache(request) is False

    manager.prepare_context_cache.assert_not_called()
    manager.drop_context_allocation.assert_not_called()
    assert manager.kv_cache_map == {}
    assert manager._completion_waiter == 7


def _attention_layer(sliding_window_size: int | None) -> AttentionLayerConfig:
    return AttentionLayerConfig(
        layer_id=0,
        buffers=[BufferConfig(role="key", size=256)],
        sliding_window_size=sliding_window_size,
    )


def _gate_manager(**overrides: object) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager._reserves_disagg_completion = True
    manager.max_total_draft_tokens = 0
    manager._shared_draft_block_width = 0
    fields = dict(
        is_disagg=True,
        _can_evict=False,
        _only_remote_below_gpu=False,
        is_draft=False,
        max_beam_width=1,
        mapping=SimpleNamespace(pp_size=1),
        max_seq_len=64,
        kv_cache_manager_py_config=SimpleNamespace(layers=[_attention_layer(None)]),
        kv_connector_manager=_ConnectorDouble(),
        enable_disagg_completion_reservation=False,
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
        # A window that covers max_seq_len behaves as full attention.
        (
            dict(kv_cache_manager_py_config=SimpleNamespace(layers=[_attention_layer(64)])),
            True,
        ),
        (dict(is_disagg=False), False),
        (dict(_can_evict=True), False),
        # With the configuration off, only a serving connector that declares it turns it on.
        (dict(kv_connector_manager=None), False),
        (dict(kv_connector_manager=_ConnectorDouble(declares=False)), False),
        # Only an explicit True counts, not a truthy value such as a mock's attribute.
        (dict(kv_connector_manager=_ConnectorDouble(declares="yes")), False),
        (dict(kv_connector_manager=_ConnectorDouble(capacity_only=True)), False),
        (dict(is_draft=True), False),
        (dict(max_beam_width=2), False),
        (dict(mapping=SimpleNamespace(pp_size=2)), False),
        (
            dict(kv_cache_manager_py_config=SimpleNamespace(layers=[_attention_layer(16)])),
            False,
        ),
        (
            dict(
                kv_cache_manager_py_config=SimpleNamespace(
                    layers=[
                        _attention_layer(None),
                        SsmLayerConfig(
                            layer_id=1, buffers=[BufferConfig(role="ssm_state", size=256)]
                        ),
                    ]
                )
            ),
            False,
        ),
        # The configuration opts in without a declaring connector, under the same conditions.
        (dict(kv_connector_manager=None, enable_disagg_completion_reservation=True), True),
        (
            dict(
                kv_connector_manager=_ConnectorDouble(declares=False),
                enable_disagg_completion_reservation=True,
            ),
            True,
        ),
        (
            dict(
                kv_connector_manager=None,
                enable_disagg_completion_reservation=True,
                is_disagg=False,
            ),
            False,
        ),
        (
            dict(
                kv_connector_manager=None,
                enable_disagg_completion_reservation=True,
                _can_evict=True,
            ),
            False,
        ),
        (
            dict(
                kv_connector_manager=None,
                enable_disagg_completion_reservation=True,
                mapping=SimpleNamespace(pp_size=2),
            ),
            False,
        ),
        (
            dict(
                kv_connector_manager=None,
                enable_disagg_completion_reservation=True,
                kv_cache_manager_py_config=SimpleNamespace(layers=[_attention_layer(16)]),
            ),
            False,
        ),
    ],
    ids=[
        "full_attention",
        "window_covers_max_seq_len",
        "not_disagg",
        "eviction_tier",
        "no_connector",
        "undeclared_connector",
        "truthy_non_bool_declaration",
        "capacity_only_connector",
        "draft",
        "beam_search",
        "pipeline_parallel",
        "sliding_window",
        "recurrent_layer",
        "config_without_connector",
        "config_with_undeclared_connector",
        "config_not_disagg",
        "config_eviction_tier",
        "config_pipeline_parallel",
        "config_sliding_window",
    ],
)
def test_completion_reservation_gate(overrides: dict, applies: bool) -> None:
    assert _gate_manager(**overrides)._disagg_completion_reservation_applies() is applies


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "env, applies", [(None, True), ("0", False)], ids=["model_opt_in", "env_opt_out"]
)
def test_model_opt_in_requests_the_reservation(
    env: str | None, applies: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model's opt-in turns the reservation on without a connector or configuration.

    `TRTLLM_DISAGG_GEN_COMPLETION_RESERVATION=0` overrides it.
    """
    if env is None:
        monkeypatch.delenv(GEN_COMPLETION_RESERVATION_ENV, raising=False)
    else:
        monkeypatch.setenv(GEN_COMPLETION_RESERVATION_ENV, env)
    manager = _gate_manager(kv_connector_manager=None, gen_completion_reservation=True)
    assert manager._disagg_completion_reservation_applies() is applies


@pytest.mark.cpu_only
@pytest.mark.parametrize("clamps", [False, True], ids=["rejects_on_arrival", "model_opt_in"])
def test_post_warmup_remeasure_clamps_only_under_the_model_opt_in(clamps: bool) -> None:
    """Only the model's opt-in lowers max_seq_len to what the free pool holds after warmup.

    One free 4-token block and a one-token headroom leave room for 3 tokens. Without the
    opt-in, max_seq_len stays and an impossible request is rejected when it arrives.
    """
    manager = _context_reservation_manager(available=1)
    manager.is_estimating_kv_cache = False
    manager._clamps_to_completion_pool = clamps
    manager.remeasure_disagg_completion_cap()
    assert manager.max_seq_len == (3 if clamps else 64)
    assert manager._disagg_max_seq_len_clamped_after_warmup is clamps


def _real_manager(
    kv_cache_config: KvCacheConfig | None = None, **overrides: object
) -> KVCacheManagerV2:
    """A one-layer manager whose tiny GPU pool makes page pressure reachable.

    Its connector declares the reservation unless `kv_connector_manager` is overridden.
    """
    if kv_cache_config is None:
        kv_cache_config = KvCacheConfig(
            enable_block_reuse=False,
            host_cache_size=0,
            max_gpu_total_bytes=128 << 10,
            max_util_for_resume=1.0,
        )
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
        is_disagg=True,
        kv_connector_manager=_ConnectorDouble(),
    )
    kwargs.update(overrides)
    torch.cuda.init()
    return KVCacheManagerV2(kv_cache_config, CacheType.SELF, **kwargs)


def _gen_init_request(request_id: int, prompt: int, output: int) -> LlmRequest:
    request = LlmRequest(
        request_id=request_id,
        max_new_tokens=output,
        input_tokens=[request_id] * prompt,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    request.state = LlmRequestState.DISAGG_GENERATION_INIT
    return request


@pytest.mark.parametrize("reserve_growth", [False, True])
@pytest.mark.parametrize("enable_block_reuse", [False, True])
def test_disagg_generation_progress_under_real_gpu_page_pressure(
    reserve_growth: bool, enable_block_reuse: bool
) -> None:
    """Prompt-only admission can fill the pool before either request finishes.

    Use the real allocator and admission path; the control disables only the reservation.
    The guarded path must defer the second long prompt, keep a later short request
    behind the waiting request, and release reservations on free.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    manager = _real_manager(
        KvCacheConfig(
            enable_block_reuse=enable_block_reuse,
            host_cache_size=0,
            max_gpu_total_bytes=128 << 10,
            max_util_for_resume=1.0,
        )
    )
    try:
        assert manager._disagg_completion_pool_counts == {0: 1}
        if not reserve_growth:
            manager._reserves_disagg_completion = False
            manager._disagg_completion_pool_counts.clear()
        total_blocks = manager.get_kv_cache_stats().max_num_blocks
        prompt_len = total_blocks // 3 * manager.tokens_per_block
        assert prompt_len >= 8
        # Allocation granularity can make the physical pool larger than the tiny
        # requested byte quota. Keep this pressure probe within the actual table.
        assert 2 * prompt_len < manager.max_seq_len

        first = _gen_init_request(1, prompt_len, prompt_len)
        second = _gen_init_request(2, prompt_len, prompt_len)
        short = _gen_init_request(3, 4, 1)

        assert manager.prepare_disagg_gen_init(first)
        assert manager.kv_cache_map[1].capacity == prompt_len
        assert manager.prepare_disagg_gen_init(second) is not reserve_growth
        first.state = LlmRequestState.GENERATION_IN_PROGRESS
        if reserve_growth:
            assert 2 not in manager.kv_cache_map
            assert 2 not in manager._disagg_completion_limits
            assert not manager.prepare_disagg_gen_init(short)
            for _ in range(prompt_len):
                assert manager.try_allocate_generation(first)
            manager.free_resources(first)
            assert 1 not in manager._disagg_completion_limits
            assert manager.prepare_disagg_gen_init(second)
            # Cancellation must return both the physical pages and the logical bound.
            manager.free_resources(second)
            assert manager.prepare_disagg_gen_init(short)
            manager.free_resources(short)
            assert not manager._disagg_completion_limits
            assert manager.get_kv_cache_stats().free_num_blocks == total_blocks
        else:
            second.state = LlmRequestState.GENERATION_IN_PROGRESS
            for _ in range(prompt_len):
                first_fits = manager.try_allocate_generation(first)
                second_fits = manager.try_allocate_generation(second)
                if not first_fits and not second_fits:
                    break
            else:
                pytest.fail("The unguarded control did not exhaust its GPU KV pool")
    finally:
        manager.shutdown()


@pytest.mark.parametrize("disable_overlap_scheduler", [False, True], ids=["overlap", "sequential"])
def test_step_past_the_final_token_follows_the_scheduler_mode(
    disable_overlap_scheduler: bool,
) -> None:
    """Without speculation or pipeline parallelism no step follows a request's last token.

    The overlap scheduler still leaves a context-only request one pass before its handoff.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    manager = _real_manager(disable_overlap_scheduler=disable_overlap_scheduler)
    try:
        assert manager._steps_past_final_token == 0
        assert manager._schedules_before_results is not disable_overlap_scheduler
    finally:
        manager.shutdown()


@pytest.mark.parametrize("model_opt_in", [False, True], ids=["connector", "model_opt_in"])
def test_only_the_model_opt_in_clamps_max_seq_len_to_the_free_pool(
    model_opt_in: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model that opts in has max_seq_len lowered so its longest bound fits the free pool.

    A connector or configuration opt-in measures no cap and keeps max_seq_len; an impossible
    request is rejected when it arrives instead.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.delenv(GEN_COMPLETION_RESERVATION_ENV, raising=False)
    overrides = (
        dict(kv_connector_manager=None, gen_completion_reservation=True) if model_opt_in else {}
    )
    manager = _real_manager(**overrides)
    try:
        assert manager._disagg_completion_pool_counts == {0: 1}
        assert manager._clamps_to_completion_pool is model_opt_in
        cap = manager._disagg_completion_cap_blocks
        if model_opt_in:
            longest = ceil_div(
                manager.max_seq_len + manager._generation_kv_capacity_headroom,
                manager._ledger_tokens_per_block,
            )
            assert longest <= cap
        else:
            assert cap is None
    finally:
        manager.shutdown()


_GATE_DEFAULT_CONFIG = dict(
    enable_block_reuse=False,
    host_cache_size=0,
    max_gpu_total_bytes=128 << 10,
    max_util_for_resume=1.0,
)


@pytest.mark.parametrize(
    "config_overrides, manager_overrides, expected",
    [
        ({}, {}, {0: 1}),
        ({}, dict(is_disagg=False), {}),
        # An explicit host tier; the automatic one depends on the host's memory.
        (dict(host_cache_size=16 << 20), {}, {}),
        # Without either opt-in, a server with no tier below GPU uses unreserved admission.
        ({}, dict(kv_connector_manager=None), {}),
        ({}, dict(kv_connector_manager=_ConnectorDouble(declares=False)), {}),
        ({}, dict(kv_connector_manager=_ConnectorDouble(capacity_only=True)), {}),
        ({}, dict(max_beam_width=2), {}),
        ({}, dict(is_draft=True), {}),
        (dict(max_attention_window=[16]), {}, {}),
        # The configuration opts a server with no connector in, under the same conditions.
        (dict(enable_disagg_completion_reservation=True), dict(kv_connector_manager=None), {0: 1}),
        (
            dict(enable_disagg_completion_reservation=True),
            dict(kv_connector_manager=None, is_disagg=False),
            {},
        ),
        (
            dict(enable_disagg_completion_reservation=True),
            dict(kv_connector_manager=None, is_draft=True),
            {},
        ),
    ],
    ids=[
        "baseline",
        "not_disagg",
        "host_tier",
        "no_connector",
        "undeclared_connector",
        "capacity_only_connector",
        "beam_search",
        "draft",
        "sliding_window",
        "config_without_connector",
        "config_not_disagg",
        "config_draft",
    ],
)
def test_completion_reservation_gate_on_a_real_manager(
    config_overrides: dict,
    manager_overrides: dict,
    expected: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The constructor turns the reservation on only where the gate allows it.

    A target manager whose configuration asks for the reservation where it cannot apply says so;
    a draft manager, which never reserves, stays quiet, and so does the estimation manager, which
    is built without the connector. Pipeline parallelism needs one process per rank;
    `test_completion_reservation_gate` covers that clause.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    warned: list[str] = []
    monkeypatch.setattr(logger, "warning", lambda *msg: warned.append(" ".join(map(str, msg))))
    config = dict(_GATE_DEFAULT_CONFIG)
    config.update(config_overrides)
    manager = _real_manager(KvCacheConfig(**config), **manager_overrides)
    try:
        assert manager._disagg_completion_pool_counts == expected
        assert manager._disagg_completion_limits == {}
        ignored = (
            (
                config.get("enable_disagg_completion_reservation", False)
                or (
                    manager.kv_connector_manager is not None
                    and manager.kv_connector_manager.requires_completion_reservation
                )
            )
            and not expected
            and not manager_overrides.get("is_draft", False)
            and not manager_overrides.get("is_estimating_kv_cache", False)
        )
        assert any("enable_disagg_completion_reservation" in msg for msg in warned) is ignored
    finally:
        manager.shutdown()


@pytest.mark.parametrize(
    "connector",
    [None, _ConnectorDouble(declares=False)],
    ids=["no_connector", "undeclared_connector"],
)
def test_admission_is_unchanged_without_the_opt_in(connector: _ConnectorDouble | None) -> None:
    """A disaggregated server with no tier below GPU uses unreserved admission unless asked.

    Two generation-init requests whose completion bounds together exceed the pool are both
    admitted, and a first context chunk is neither deferred nor bounded.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    manager = _real_manager(kv_connector_manager=connector)
    try:
        assert not manager.can_evict
        assert manager._disagg_completion_pool_counts == {}
        total_blocks = manager.get_kv_cache_stats().max_num_blocks
        prompt_len = total_blocks // 3 * manager.tokens_per_block
        assert prompt_len >= 8
        first = _gen_init_request(1, prompt_len, prompt_len)
        second = _gen_init_request(2, prompt_len, prompt_len)
        # Each bound covers twice the prompt, so the two cannot both fit the pool.
        assert 2 * manager._disagg_generation_limit(first, prompt_len) > total_blocks

        assert manager.prepare_disagg_gen_init(first)
        assert manager.prepare_disagg_gen_init(second)
        assert manager._disagg_completion_limits == {}

        context = LlmRequest(
            request_id=3,
            max_new_tokens=1,
            input_tokens=[3] * prompt_len,
            sampling_config=SamplingConfig(1),
            is_streaming=False,
        )
        assert manager.reserve_context_completion(context)
        assert manager._disagg_completion_limits == {}

        manager.free_resources(first)
        manager.free_resources(second)
        assert manager.get_kv_cache_stats().free_num_blocks == total_blocks
    finally:
        manager.shutdown()


def test_config_opt_in_reserves_decode_headroom_without_a_connector() -> None:
    """A generation server with no connector reserves decode headroom when configured to.

    The same pair of generation-init requests that unreserved admission admits together is split: the second
    waits until the first frees its bound. A local full request also reserves its
    decode growth after the older waiter is admitted.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    manager = _real_manager(
        KvCacheConfig(**_GATE_DEFAULT_CONFIG, enable_disagg_completion_reservation=True),
        kv_connector_manager=None,
    )
    try:
        assert manager._disagg_completion_pool_counts == {0: 1}
        total_blocks = manager.get_kv_cache_stats().max_num_blocks
        prompt_len = total_blocks // 3 * manager.tokens_per_block
        assert prompt_len >= 8
        first = _gen_init_request(1, prompt_len, prompt_len)
        second = _gen_init_request(2, prompt_len, prompt_len)

        assert manager.prepare_disagg_gen_init(first)
        assert 1 in manager._disagg_completion_limits
        assert not manager.prepare_disagg_gen_init(second)
        assert 2 not in manager.kv_cache_map
        assert 2 not in manager._disagg_completion_limits

        context = LlmRequest(
            request_id=3,
            max_new_tokens=2,
            input_tokens=[3] * prompt_len,
            sampling_config=SamplingConfig(1),
            is_streaming=False,
        )
        assert not manager.reserve_context_completion(context)
        assert 3 not in manager._disagg_completion_limits

        manager.free_resources(first)
        assert manager.prepare_disagg_gen_init(second)
        manager.free_resources(second)
        assert manager.reserve_context_completion(context)
        assert manager._disagg_completion_limits[3] == manager._disagg_generation_limit(
            context, prompt_len
        )
        manager._disagg_completion_limits.pop(3)
        assert not manager._disagg_completion_limits
        assert manager.get_kv_cache_stats().free_num_blocks == total_blocks
    finally:
        manager.shutdown()


def test_reverted_gen_init_releases_its_completion_bound() -> None:
    """A generation-init admission that the coordinator reverts leaves no bound behind.

    This follows DisaggTransferCoordinator.revert_deferred_gen_init, which reaches
    revert_allocate_context through PyExecutor._revert_ctx_alloc. A fresh gen-init holds
    history past its pre-resize capacity of zero, so revert frees its cache outright; the
    test pins that no bound leaks and that the request is admitted again afterwards.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    manager = _real_manager()
    try:
        assert manager._disagg_completion_pool_counts == {0: 1}
        total_blocks = manager.get_kv_cache_stats().max_num_blocks
        prompt_len = total_blocks // 3 * manager.tokens_per_block
        assert prompt_len >= 8
        request = _gen_init_request(1, prompt_len, prompt_len)

        assert manager.prepare_disagg_gen_init(request)
        assert 1 in manager._disagg_completion_limits

        assert not manager.revert_allocate_context(request)
        assert 1 not in manager._disagg_completion_limits
        assert 1 not in manager.kv_cache_map
        assert manager.get_kv_cache_stats().free_num_blocks == total_blocks

        assert manager.prepare_disagg_gen_init(request)
        assert 1 in manager._disagg_completion_limits
        manager.free_resources(request)
        assert not manager._disagg_completion_limits
    finally:
        manager.shutdown()


@pytest.mark.cpu_only
@pytest.mark.parametrize("chunked", [False, True])
def test_deferred_newcomers_skip_cache_preparation(chunked: bool) -> None:
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
        BudgetTracker,
        KVCacheV2Scheduler,
        ScheduleAction,
    )

    manager = _context_reservation_manager(available=0)
    assert not manager.reserve_context_completion(_first_chunk())
    manager._get_storage_statistics.reset_mock()
    scheduler = object.__new__(KVCacheV2Scheduler)
    scheduler.kv_cache_manager = manager
    scheduler._prepare_context_pair = Mock(side_effect=AssertionError("unnecessary prefix walk"))
    budget = Mock(spec=BudgetTracker)
    preempt = Mock(side_effect=AssertionError("admitted request must keep running"))
    schedule_candidate = (
        scheduler._try_schedule_context_chunked if chunked else scheduler._try_schedule_context_full
    )
    for request_id in range(8, 520):
        assert schedule_candidate(_first_chunk(py_request_id=request_id), budget, preempt) == (
            ScheduleAction.SKIP,
            0,
            False,
        )
    manager._get_storage_statistics.assert_not_called()
    scheduler._prepare_context_pair.assert_not_called()


@pytest.mark.parametrize("enable_block_reuse", [False, True])
@pytest.mark.parametrize("generation_only", [False, True])
def test_maximum_sequence_request_is_admitted_on_an_idle_gpu_pool(
    enable_block_reuse: bool,
    generation_only: bool,
) -> None:
    """Conservative padding must not make an otherwise idle server defer forever."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    config = dict(_GATE_DEFAULT_CONFIG, enable_block_reuse=enable_block_reuse)
    manager = _real_manager(KvCacheConfig(**config))
    request = _gen_init_request(23, 4, manager.max_seq_len - 4)
    try:
        if generation_only:
            assert manager.prepare_disagg_gen_init(request)
        else:
            request.state = LlmRequestState.CONTEXT_INIT
            assert manager.prepare_context(request)
            assert manager.reserve_context_completion(request)
        assert manager._disagg_completion_limits[23] <= manager._disagg_completion_capacity
        manager.free_resources(request)
        assert not manager._disagg_completion_limits
    finally:
        manager.shutdown()


@pytest.mark.parametrize("context_only", [False, True])
def test_completion_capacity_excludes_retained_dummy_pages(context_only: bool) -> None:
    """Warmup/lazy padding pages cannot be promised to an admitted request."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    manager = _real_manager(
        KvCacheConfig(
            enable_block_reuse=True,
            host_cache_size=0,
            max_gpu_total_bytes=128 << 10,
            max_util_for_resume=1.0,
        )
    )
    dummy = _gen_init_request(900, 4, 1)
    dummy.is_dummy_request = True
    try:
        original = manager.completion_capacity()
        assert original is not None and original > 3
        assert manager.prepare_context_cache(dummy) is not None
        cache = manager.kv_cache_map[dummy.request_id]
        assert cache.resize(4)
        assert manager.completion_capacity() == original - 1
        # Late resizing is reflected without rebuilding the capacity snapshot.
        assert cache.resize(8)
        usable = original - 2
        assert manager.completion_capacity() == usable
        end = (usable - 1) * manager.tokens_per_block
        if context_only:
            from tensorrt_llm.bindings.internal.batch_manager import LlmRequestType

            request = LlmRequest(
                request_id=901,
                max_new_tokens=1,
                input_tokens=[901] * end,
                sampling_config=SamplingConfig(1),
                is_streaming=False,
                llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
            )
        else:
            request = _gen_init_request(901, 4, end - 4)
        manager.validate_completion_capacity(request)
        assert manager._disagg_completion_limit(end) == usable
        if context_only:
            assert manager.prepare_context(request)
            assert manager.reserve_context_completion(request)
            assert manager.resize_context(request, end)
        else:
            assert manager.prepare_disagg_gen_init(request)
        assert manager.completion_capacity() == usable
        manager.free_resources(request)
        impossible = _gen_init_request(902, 4, original * manager.tokens_per_block - 4)
        with pytest.raises(ValueError, match="after retained padding allocations"):
            manager.validate_completion_capacity(impossible)
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

        executor = object.__new__(PyExecutor)
        executor.kv_cache_manager = manager
        executor.kv_connector_manager = None
        executor._is_kv_manager_v2 = True
        # Read before the capacity check; without it the request would fail
        # with an AttributeError the assertions below could not tell apart.
        executor.model_engine = SimpleNamespace()
        executor.waiting_queue = Mock()
        executor.active_requests = []
        executor._fetch_new_requests = Mock(return_value=[impossible])
        executor._handle_errors = Mock()
        assert executor._fetch_and_activate_new_requests() == []
        executor._handle_errors.assert_called_once()
        assert executor._handle_errors.call_args.kwargs == {
            "requests": [impossible],
            "charge_budget": False,
        }
        assert "after retained padding allocations" in executor._handle_errors.call_args.args[0]
        assert manager._completion_waiter is None
        small = _gen_init_request(903, 4, 1)
        manager.validate_completion_capacity(small)
        assert manager.prepare_disagg_gen_init(small)
        manager.free_resources(small)
        manager.free_resources(dummy)
        assert manager.completion_capacity() == original
    finally:
        manager.shutdown()


@pytest.mark.parametrize("is_gen", [False, True])
def test_padding_dummy_allocated_after_admission_keeps_the_admitted_bound(is_gen: bool) -> None:
    """A padding cache allocated after admission cannot take an admitted request's growth.

    The admitted request holds its prompt pages and reserves its decode growth
    without pages, so the idle pool exactly covers that growth. A padding dummy
    allocated then, by attention-DP padding or a lazy CUDA graph padding
    request, is refused instead, and the admitted request still reaches its
    last token. Once the request is gone, the dummy fits and records the
    generation step it still takes.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    manager = _real_manager(
        KvCacheConfig(**_GATE_DEFAULT_CONFIG, enable_disagg_completion_reservation=True),
        kv_connector_manager=None,
    )
    try:
        capacity = manager.completion_capacity()
        assert capacity is not None and capacity > 3
        tokens_per_block = manager.tokens_per_block
        prompt_len = 2 * tokens_per_block
        request = _gen_init_request(1, prompt_len, capacity * tokens_per_block - prompt_len)
        assert manager.prepare_disagg_gen_init(request)
        assert manager._disagg_completion_limits[1] == capacity
        free_blocks = manager.get_kv_cache_stats().free_num_blocks

        assert manager.add_dummy_requests([900], is_gen=is_gen) is None
        assert 900 not in manager.kv_cache_map
        assert 900 not in manager._completion_dummy_limits
        assert manager.get_kv_cache_stats().free_num_blocks == free_blocks
        # The admitted request still grows to its last output token.
        assert manager.kv_cache_map[1].resize(capacity * tokens_per_block)
        manager.free_resources(request)

        dummies = manager.add_dummy_requests([900], is_gen=is_gen)
        assert dummies is not None
        dummy_cache = manager.kv_cache_map[900]
        step_capacity = dummy_cache.capacity + int(is_gen)
        assert manager._completion_dummy_limits[900] == max(
            dummy_cache.num_blocks, -(-step_capacity // tokens_per_block)
        )
        manager.free_resources(dummies[0])
        assert not manager._completion_dummy_limits
        assert manager.completion_capacity() == capacity
    finally:
        manager.shutdown()


def _estimation_manager(gpu_pages: list[int]) -> KVCacheManagerV2:
    """A reserving estimation-phase manager whose GPU pool reports `gpu_pages`."""
    from collections import deque
    from dataclasses import dataclass

    from tensorrt_llm.runtime.kv_cache_manager_v2 import GPU_LEVEL, GpuCacheTierConfig

    mgr = object.__new__(KVCacheManagerV2)
    mgr.mapping = Mapping()
    mgr.is_estimating_kv_cache = True
    mgr.is_draft = False
    mgr.kv_connector_manager = None
    mgr._remote_donor = None
    mgr._sparse_kv_offload = None
    mgr.mixed_precision_low_dtype = None
    mgr.layer_specs = None
    mgr._appended_draft_layer_specs = {}
    mgr._region_layout = None
    mgr.enable_stats = False
    mgr.event_manager = None
    mgr.num_pools = 1
    mgr.is_vswa = False
    mgr.tokens_per_block = 32
    mgr.max_seq_len = 256
    mgr.max_blocks_per_seq = 8
    mgr._index_mapper_capacity = 4
    mgr._gpu_max_tokens = 256
    mgr.kv_cache_map = {}
    mgr._guard_page_by_layer = {}
    mgr._guard_page_value = None
    mgr._guard_page_fill = ""
    mgr._defer_close_enabled = False
    mgr._deferred_closes = deque()
    mgr.conversation_manager = None
    mgr._sharing = None

    quotas = {GPU_LEVEL: 64 << 20}

    @dataclass
    class _Config:
        cache_tiers: list[object]

    mgr.kv_cache_manager_py_config = _Config(
        cache_tiers=[GpuCacheTierConfig(quota=quotas[GPU_LEVEL])]
    )

    def _resize(level: int, quota: int) -> bool:
        quotas[level] = int(quota)
        return True

    mgr.impl = SimpleNamespace(
        resize=Mock(side_effect=_resize),
        get_quota=lambda level: quotas[level],
        clear_reusable_blocks=Mock(),
        clamp_max_seq_len_for_mem=lambda _bs, upper: upper,
    )
    mgr.num_extra_kv_tokens = 0
    mgr._kv_reserve_draft_tokens = 0
    mgr.max_draft_len = 0
    mgr._generation_kv_capacity_headroom = 1
    mgr._ledger_tokens_per_block = 32
    mgr._prepare_page_table_tensor = Mock()
    mgr.check_invalid_values_in_kv_cache = Mock(return_value=False)
    mgr.enable_deferred_close = Mock()
    mgr.release_guard_page_for_sleep = Mock(return_value=False)
    mgr.restore_guard_page_after_sleep = Mock()

    mgr._reserves_disagg_completion = True
    mgr._disagg_completion_pool_counts = {0: 1}
    mgr._disagg_completion_limits = {}
    mgr._completion_dummy_ids = set()
    mgr._completion_dummy_limits = {}
    # Each measurement reads the next pool size: profiling first, then final.
    mgr._get_storage_statistics = Mock(
        side_effect=[{0: SimpleNamespace(available=pages)} for pages in gpu_pages]
    )
    mgr._measure_disagg_completion_capacity()
    return mgr


@pytest.mark.cpu_only
def test_in_place_expansion_measures_the_final_pool() -> None:
    # The profiling pool holds 128 pages; the serving pool holds 160.
    expanded = _estimation_manager([128, 160])
    assert expanded.completion_capacity() == 128
    config = KvCacheConfig(use_kv_cache_manager_v2=True, max_gpu_total_bytes=512 << 20)

    assert expanded.expand_from_estimation(config, max_seq_len=4112) is True

    # A fresh serving manager at the same quota measures the same 160 pages, so
    # a 4,100-token request needing 129 pages fits after expansion too.
    fresh = _estimation_manager([160])
    assert expanded.completion_capacity() == fresh.completion_capacity() == 160


@pytest.mark.cpu_only
def test_queued_disagg_gen_init_rejection_gate_and_stall_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejected disagg gen-init gate owner holding no KV pages still defers
    deadlock victim selection so a younger waiter survives and runs once cleanup
    releases the gate; rejected non-owners are excluded from both victim
    selection and the stall summary when another request is genuinely stalled."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import BlockReusePolicy
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
    from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy

    monkeypatch.setattr(torch.cuda, "Event", Mock(return_value=Mock()))

    manager = _context_reservation_manager(available=9)
    manager._disagg_completion_capacity = 10
    manager._completion_dummy_ids = set()
    manager.tokens_per_block = 4
    manager.max_beam_width = 1
    manager.kv_cache_map = {}
    manager.kv_connector_manager = None
    manager.conversation_manager = None
    manager._sharing = None
    manager._stream = Mock()
    manager._pending_preemption = {}
    manager._waiter_snapshot_points = None
    manager._allocated_draft_lens = {}
    manager._retained_generation_allocations = {}
    manager._inflight_draft_lens = {}
    manager._completion_limits = {}
    manager._keep_growth_block = False
    manager._request_stats_enabled_ids = set()
    manager._fresh_pages_filled = {}
    manager._disagg_receive_ready = {}
    manager._on_allocation_stream = set()
    manager._allocation_ready = {}
    manager._host_history_reservations = None
    manager._fill_fresh_kv_pages = Mock()
    manager._log_window_crossing = Mock()
    manager.impl = SimpleNamespace(cache_tier_list=[0], any_remote_level_failed=False)
    manager._remove_kv_cache = lambda rid: manager.kv_cache_map.pop(rid, None)

    admittable: dict[int, bool] = {}

    def prepare_context_cache(req: LlmRequest) -> int | None:
        if not admittable.get(req.py_request_id, True):
            return None
        manager.kv_cache_map.setdefault(
            req.py_request_id,
            Mock(num_blocks=0, capacity=0, is_active=True, resize=Mock(return_value=True)),
        )
        return 0

    manager.prepare_context_cache = prepare_context_cache
    manager.has_pending_preemption = lambda: False
    manager.can_share_inflight_prefix = False
    manager.enable_partial_reuse = True
    manager.enable_joint_kv_cache_reuse = False
    manager.block_reuse_policy = BlockReusePolicy.PER_REQUEST
    manager._can_evict = False
    manager._only_remote_below_gpu = False
    manager.is_vswa = False
    manager.reuse_match_backoff = 0

    scheduler = KVCacheV2Scheduler(
        max_batch_size=8,
        max_num_tokens=1000,
        kv_cache_manager=manager,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
    )
    scheduler._DEADLOCK_STALL_ITERS = 3

    # req1 needs ceil((32 + 7 + 1) / 4) = 10 blocks (> 9 available, <= 10 capacity)
    # and owns _completion_waiter without allocating any KV pages; req2 needs 3 blocks
    # and waits behind req1's disaggregated completion gate.
    req1 = _gen_init_request(1, 32, 7)
    req2 = _gen_init_request(2, 8, 3)

    for expected_stall in (1, 2):
        out = scheduler.schedule_request([req1, req2], set())
        assert out.fitting_disagg_gen_init_requests == []
        assert out.failed_requests == []
        assert scheduler._stalled_schedules == expected_stall
        assert 1 not in manager.kv_cache_map
        assert manager._completion_waiter == 1

    # Threshold pass: a live padding cache shrinks completion_capacity() 10 -> 9.
    # req1 raises CompletionCapacityError with no KV cache yet still owns the
    # disaggregated completion gate until terminal cleanup frees it.
    manager._completion_dummy_ids.add(99)
    manager.kv_cache_map[99] = Mock(num_blocks=1)
    out = scheduler.schedule_request([req1, req2], set())
    assert out.fitting_disagg_gen_init_requests == []
    assert out.failed_requests == []
    assert scheduler._stalled_schedules == 2
    assert 1 not in manager.kv_cache_map
    assert manager._completion_waiter == 1
    [(failed, _)] = scheduler.take_lost_kv_requests()
    assert failed is req1

    # Terminal cleanup releases the disaggregated completion gate so req2 runs next.
    req1.state = LlmRequestState.GENERATION_COMPLETE
    manager.free_resources(req1)
    out = scheduler.schedule_request([req2], set())
    assert manager._completion_waiter is None
    assert out.fitting_disagg_gen_init_requests == [req2]
    assert out.failed_requests == []
    assert scheduler._stalled_schedules == 0
    manager.free_resources(req2)

    # Rejected non-owners holding neither KV pages nor the gate must be excluded
    # from both deadlock victim selection and the stall warning summary when
    # another generation-init request is genuinely stalled.
    stalled = _gen_init_request(6, 8, 3)
    admittable[6] = False
    for expected_stall in (1, 2):
        out = scheduler.schedule_request([stalled], set())
        assert out.failed_requests == []
        assert scheduler._stalled_schedules == expected_stall

    # Schedule the rejected non-owner after `stalled` so newest-first victim
    # selection would pick it if queued rejections were not excluded.
    newcomer = _gen_init_request(7, 36, 4)
    with patch(
        "tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2.logger.warning"
    ) as warning_mock:
        out = scheduler.schedule_request([stalled, newcomer], set())
        assert manager._completion_waiter is None
        assert [req for req, _ in scheduler.take_lost_kv_requests()] == [newcomer]
        assert out.failed_requests == [stalled]
        assert scheduler._stalled_schedules == 0

    stall_warnings = [call.args[0] for call in warning_mock.call_args_list]
    assert any(
        "Failing stalled admissions" in msg
        and "0 generation, 0 context and 1 generation-init request(s) blocked" in msg
        and "sample_ids=[6]" in msg
        for msg in stall_warnings
    ), stall_warnings
