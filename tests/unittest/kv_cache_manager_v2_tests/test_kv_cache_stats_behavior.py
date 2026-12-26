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

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager as KVCacheManagerV1
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.bindings.internal.testing import simulate_prefill_completion_only_use_for_testing
from tensorrt_llm.llmapi.llm_args import BlockReuseConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import DEFAULT_BEAM_INDEX
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TOKENS_PER_BLOCK = 4
BYTES_PER_BLOCK = 2 << 20


@dataclass
class _StatsRequest:
    request_id: int
    tokens: list[int]
    context_remaining_length: int
    py_request_id: int = field(init=False)
    py_beam_width: int = 1
    lora_task_id: int | None = None
    cache_salt: str | None = None
    is_first_context_chunk: bool = True
    is_last_context_chunk: bool = True
    is_encoder_init_state: bool = False
    is_dummy_request: bool = False
    is_context_only_request: bool = False
    is_attention_dp_dummy: bool = False
    is_cuda_graph_dummy: bool = False
    is_disagg_generation_init_state: bool = False
    is_disagg_generation_transmission_complete: bool = False
    is_finished_due_to_cancellation: bool = False
    context_phase_params: None = None
    kv_cache_retention_config: None = None
    return_perf_metrics: bool = False
    py_draft_tokens: list[int] = field(default_factory=list)
    draft_tokens: list[int] = field(default_factory=list)
    state: LlmRequestState = LlmRequestState.GENERATION_IN_PROGRESS
    context_current_position: int = 0
    py_served_prefix_end: int = 0
    context_chunk_size: int = 0
    expect_snapshot_points: list[int] = field(default_factory=list)
    prepopulated_prompt: tuple[int, int] | None = None
    kv_cache_perf_metric_calls: list[dict[str, int]] = field(default_factory=list)
    multimodal_hashes: None = None
    multimodal_positions: None = None
    multimodal_lengths: None = None

    def __post_init__(self) -> None:
        self.py_request_id = self.request_id
        self.context_chunk_size = self.context_remaining_length

    @property
    def prompt_len(self) -> int:
        return len(self.tokens)

    @property
    def is_dummy(self) -> bool:
        return self.is_attention_dp_dummy or self.is_cuda_graph_dummy or self.is_dummy_request

    def get_tokens(self, beam_id: int = DEFAULT_BEAM_INDEX) -> list[int]:
        assert beam_id == DEFAULT_BEAM_INDEX
        return self.tokens

    def get_tokens_view(self, beam_id: int = DEFAULT_BEAM_INDEX) -> np.ndarray:
        """Mirror LlmRequest.get_tokens_view, which the C++ backend takes on the reuse path.

        The real binding returns a zero-copy contiguous 1-D int32 view of the token buffer;
        the dtype matters because it selects the C++ int32 ingest fast path.
        """
        assert beam_id == DEFAULT_BEAM_INDEX
        return np.asarray(self.tokens, dtype=np.int32)

    def set_prepopulated_prompt_len(self, length: int, tokens_per_block: int) -> None:
        self.prepopulated_prompt = (length, tokens_per_block)
        self.context_current_position = length

    @property
    def prepopulated_prompt_len(self) -> int:
        if self.prepopulated_prompt is None:
            return 0
        return self.prepopulated_prompt[0]

    def update_kv_cache_perf_metrics(
        self,
        alloc_total_blocks: int,
        alloc_new_blocks: int,
        reused_blocks: int,
        missed_blocks: int,
    ) -> None:
        self.kv_cache_perf_metric_calls.append(
            {
                "alloc_total_blocks": alloc_total_blocks,
                "alloc_new_blocks": alloc_new_blocks,
                "reused_blocks": reused_blocks,
                "missed_blocks": missed_blocks,
            }
        )


def _create_manager(
    *,
    gpu_bytes: int,
    num_layers: int = 1,
    max_attention_window: list[int] | None = None,
    enable_block_reuse: bool = True,
    enable_partial_reuse: bool = True,
    block_reuse_policy: str = "all_reusable",
    enable_stats: bool = True,
    max_util_for_resume: float = 1.0,
) -> KVCacheManagerV2:
    # NOTE: sizing here is by max_gpu_total_bytes, not max_tokens, so
    # max_util_for_resume is a pure resume gate with no effect on the pool size
    # (KVCacheManagerV2 only applies the 1/max_util_for_resume quota inflation
    # on the max_tokens branch). Lowering it therefore starves resume() without
    # silently growing the pool underneath the test.
    return KVCacheManagerV2(
        KvCacheConfig(
            enable_block_reuse=enable_block_reuse,
            enable_partial_reuse=enable_partial_reuse,
            max_gpu_total_bytes=gpu_bytes,
            max_util_for_resume=max_util_for_resume,
            max_attention_window=max_attention_window,
            block_reuse_config=BlockReuseConfig(policy=block_reuse_policy),
        ),
        CacheType.SELF,
        num_layers=num_layers,
        num_kv_heads=128,
        head_dim=1024,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=16,
        max_batch_size=2,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
        vocab_size=4096,
        enable_stats=enable_stats,
    )


def _create_v1_manager(
    *,
    gpu_bytes: int,
    enable_block_reuse: bool = True,
) -> KVCacheManagerV1:
    max_gpu_blocks = gpu_bytes // BYTES_PER_BLOCK
    return KVCacheManagerV1(
        KvCacheConfig(
            enable_block_reuse=enable_block_reuse,
            enable_partial_reuse=True,
            max_tokens=max_gpu_blocks * TOKENS_PER_BLOCK,
        ),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=128,
        head_dim=1024,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=16,
        max_batch_size=2,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
    )


def _create_llm_request(
    request_id: int,
    tokens: list[int],
    max_new_tokens: int = 1,
) -> LlmRequest:
    sampling_params = SamplingParams()
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=max_new_tokens,
        input_tokens=tokens,
        sampling_config=SamplingConfig(sampling_params._get_sampling_config()),
        is_streaming=False,
    )


def _context_batch(*requests) -> ScheduledRequests:
    batch = ScheduledRequests()
    for request in requests:
        batch.append_context_request(request)
    return batch


def _generation_batch(request: _StatsRequest) -> ScheduledRequests:
    batch = ScheduledRequests()
    batch.append_generation_request(request)
    return batch


@pytest.fixture
def resource_guard():
    managers = []
    resources = []

    def register(manager, *requests):
        if manager not in managers:
            managers.append(manager)
        resources.extend((manager, request) for request in requests)
        return manager

    yield register

    for manager, request in reversed(resources):
        manager.free_resources(request)
    for manager in reversed(managers):
        manager.shutdown()


def _finish_context(manager: KVCacheManagerV2, request: _StatsRequest) -> None:
    request.context_current_position = request.prompt_len
    request.context_remaining_length = 0
    manager.update_context_resources(_context_batch(request))


def _commit_and_get_stats(manager: KVCacheManagerV2, batch: ScheduledRequests):
    manager.commit_scheduled_kv_cache_stats(batch)
    stats_report = manager.get_iteration_stats()
    assert stats_report is not None
    assert manager.max_seq_len in stats_report.by_window_size
    return stats_report.by_window_size[manager.max_seq_len]


def _assert_iteration_delta(
    stats,
    *,
    alloc_total: int = 0,
    alloc_new: int = 0,
    reused: int = 0,
    full_reused: int = 0,
    partial_reused: int = 0,
    missed: int = 0,
    gen_alloc: int = 0,
    intra_copy: int = 0,
    intra_copy_bytes: int = 0,
) -> None:
    assert stats.iter_alloc_total_blocks == alloc_total
    assert stats.iter_alloc_new_blocks == alloc_new
    assert stats.iter_reused_blocks == reused
    assert stats.iter_full_reused_blocks == full_reused
    assert stats.iter_partial_reused_blocks == partial_reused
    assert stats.iter_missed_blocks == missed
    assert stats.iter_gen_alloc_blocks == gen_alloc
    assert stats.iter_intra_device_copy_blocks == intra_copy
    assert stats.iter_intra_device_copy_bytes == intra_copy_bytes


def _metric_call(
    *,
    alloc_total: int = 0,
    alloc_new: int = 0,
    reused: int = 0,
    missed: int = 0,
) -> dict[str, int]:
    return {
        "alloc_total_blocks": alloc_total,
        "alloc_new_blocks": alloc_new,
        "reused_blocks": reused,
        "missed_blocks": missed,
    }


def _assert_request_stats(
    request: LlmRequest,
    *,
    alloc_total: int = 0,
    alloc_new: int = 0,
    reused: int = 0,
    missed: int = 0,
) -> None:
    assert request.alloc_total_blocks == alloc_total
    assert request.alloc_new_blocks == alloc_new
    assert request.reused_blocks == reused
    assert request.missed_blocks == missed


@pytest.mark.parametrize(
    ("is_active", "resume_succeeds", "expected_result", "expected_calls"),
    [
        (True, False, True, []),
        (False, False, False, ["resume"]),
        (False, True, True, ["resume", "restore"]),
    ],
)
def test_v2_resume_restores_offsets_only_after_execution_stream_ready(
    is_active: bool,
    resume_succeeds: bool,
    expected_result: bool,
    expected_calls: list[str],
) -> None:
    """V2 restores page tables only after resume joins the execution stream."""
    manager = object.__new__(KVCacheManagerV2)
    execution_stream = object()
    manager._stream = SimpleNamespace(cuda_stream=execution_stream)
    manager._on_allocation_stream = set()
    calls: list[str] = []

    def resume(actual_stream: object) -> bool:
        assert actual_stream is execution_stream
        calls.append("resume")
        return resume_succeeds

    kv_cache = SimpleNamespace(is_active=is_active, resume=resume)

    def restore(request_id: int, actual_cache: object) -> None:
        assert request_id == 17
        assert actual_cache is kv_cache
        calls.append("restore")

    manager._restore_page_index_bufs = restore

    assert manager._resume_and_restore(17, kv_cache) is expected_result
    assert calls == expected_calls


def _run_v1_context(manager: KVCacheManagerV1, request: LlmRequest):
    batch = _context_batch(request)
    manager.prepare_resources(batch)
    stats = manager.get_iteration_stats()[manager.max_seq_len]
    simulate_prefill_completion_only_use_for_testing(request)
    manager.update_resources(batch)
    return stats


def _run_v1_generation(manager: KVCacheManagerV1, request: LlmRequest):
    batch = _generation_batch(request)
    manager.prepare_resources(batch)
    return manager.get_iteration_stats()[manager.max_seq_len]


def _run_v2_context(manager: KVCacheManagerV2, request: LlmRequest):
    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=request.context_remaining_length)
    simulate_prefill_completion_only_use_for_testing(request)
    manager.update_context_resources(_context_batch(request))
    return _commit_and_get_stats(manager, _context_batch(request))


def _run_v2_generation(manager: KVCacheManagerV2, request: LlmRequest):
    assert manager.try_allocate_generation(request)
    return _commit_and_get_stats(manager, _generation_batch(request))


def test_stats_disabled_suppresses_v2_accounting(resource_guard) -> None:
    request = _StatsRequest(1, list(range(8)), context_remaining_length=8)
    manager = resource_guard(_create_manager(gpu_bytes=8 << 20, enable_stats=False), request)

    assert not manager.kv_cache_manager_py_config.enable_stats
    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=8)
    _finish_context(manager, request)

    manager.commit_scheduled_kv_cache_stats(_context_batch(request))
    assert manager.get_iteration_stats() is None

    kv_stats = manager.get_kv_cache_stats()
    assert kv_stats.alloc_total_blocks == 0
    assert kv_stats.alloc_new_blocks == 0
    assert kv_stats.reused_blocks == 0
    assert kv_stats.missed_blocks == 0
    assert request.kv_cache_perf_metric_calls == []


def test_context_and_generation_stats_are_reported(resource_guard) -> None:
    request = _StatsRequest(1, list(range(8)), context_remaining_length=8)
    manager = resource_guard(_create_manager(gpu_bytes=8 << 20), request)

    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=8)
    _finish_context(manager, request)

    context_stats = _commit_and_get_stats(manager, _context_batch(request))
    _assert_iteration_delta(context_stats, alloc_total=2, alloc_new=2, missed=2)
    assert request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=2, alloc_new=2, missed=2),
    ]

    assert manager.try_allocate_generation(request)
    generation_stats = _commit_and_get_stats(manager, _generation_batch(request))
    _assert_iteration_delta(generation_stats, alloc_total=1, alloc_new=1, gen_alloc=1)
    assert request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=2, alloc_new=2, missed=2),
        _metric_call(alloc_total=1, alloc_new=1),
    ]


def test_reverted_generation_allocation_does_not_report_stats(resource_guard) -> None:
    request = _StatsRequest(1, list(range(8)), context_remaining_length=8)
    manager = resource_guard(_create_manager(gpu_bytes=8 << 20), request)

    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=8)
    _finish_context(manager, request)
    _commit_and_get_stats(manager, _context_batch(request))

    assert manager.try_allocate_generation(request)
    manager.revert_allocate_generation(request)
    manager.commit_scheduled_kv_cache_stats(_generation_batch(request))
    stats_report = manager.get_iteration_stats()
    assert stats_report is not None
    _assert_iteration_delta(stats_report.by_window_size[manager.max_seq_len])


def test_reverted_context_allocation_does_not_report_pending_stats(resource_guard) -> None:
    request = _StatsRequest(1, list(range(8)), context_remaining_length=8)
    manager = resource_guard(_create_manager(gpu_bytes=8 << 20), request)

    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=4)
    request.context_current_position = 4
    request.context_remaining_length = 4
    manager.update_context_resources(_context_batch(request))
    first_chunk_stats = _commit_and_get_stats(manager, _context_batch(request))
    _assert_iteration_delta(first_chunk_stats, alloc_total=1, alloc_new=1, missed=1)
    assert request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=1, alloc_new=1, missed=1),
    ]

    request.is_first_context_chunk = False
    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=4)
    manager.revert_allocate_context(request)
    manager.commit_scheduled_kv_cache_stats(_context_batch(request))

    reverted_stats_report = manager.get_iteration_stats()
    assert reverted_stats_report is not None
    _assert_iteration_delta(reverted_stats_report.by_window_size[manager.max_seq_len])
    assert request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=1, alloc_new=1, missed=1),
    ]
    kv_stats = manager.get_kv_cache_stats()
    assert kv_stats.alloc_total_blocks == 1
    assert kv_stats.alloc_new_blocks == 1
    assert kv_stats.missed_blocks == 1

    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=4)
    _finish_context(manager, request)
    second_chunk_stats = _commit_and_get_stats(manager, _context_batch(request))
    _assert_iteration_delta(second_chunk_stats, alloc_total=1, alloc_new=1, missed=1)
    assert request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=1, alloc_new=1, missed=1),
        _metric_call(alloc_total=1, alloc_new=1, missed=1),
    ]


def test_reverted_disagg_gen_init_allocation_does_not_report_pending_stats(
    resource_guard,
) -> None:
    request = _StatsRequest(
        1,
        list(range(8)),
        context_remaining_length=8,
        is_disagg_generation_init_state=True,
    )
    manager = resource_guard(_create_manager(gpu_bytes=8 << 20), request)

    assert manager.prepare_disagg_gen_init(request)
    manager.revert_allocate_context(request)
    manager.commit_scheduled_kv_cache_stats(_context_batch(request))

    stats_report = manager.get_iteration_stats()
    assert stats_report is not None
    _assert_iteration_delta(stats_report.by_window_size[manager.max_seq_len])
    assert request.kv_cache_perf_metric_calls == []
    kv_stats = manager.get_kv_cache_stats()
    assert kv_stats.alloc_total_blocks == 0
    assert kv_stats.alloc_new_blocks == 0
    assert kv_stats.missed_blocks == 0


def test_waited_context_allocation_reports_pending_stats_when_scheduled(resource_guard) -> None:
    request = _StatsRequest(1, list(range(8)), context_remaining_length=8)
    manager = resource_guard(_create_manager(gpu_bytes=8 << 20), request)

    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=4)
    request.context_current_position = 4
    request.context_remaining_length = 4
    manager.update_context_resources(_context_batch(request))
    first_chunk_stats = _commit_and_get_stats(manager, _context_batch(request))
    _assert_iteration_delta(first_chunk_stats, alloc_total=1, alloc_new=1, missed=1)
    assert request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=1, alloc_new=1, missed=1),
    ]

    request.is_first_context_chunk = False
    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=4)

    second_chunk_stats = _commit_and_get_stats(manager, _context_batch(request))
    _assert_iteration_delta(second_chunk_stats, alloc_total=1, alloc_new=1, missed=1)
    assert request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=1, alloc_new=1, missed=1),
        _metric_call(alloc_total=1, alloc_new=1, missed=1),
    ]
    kv_stats = manager.get_kv_cache_stats()
    assert kv_stats.alloc_total_blocks == 2
    assert kv_stats.alloc_new_blocks == 2
    assert kv_stats.missed_blocks == 2

    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=4)
    _finish_context(manager, request)
    second_chunk_stats = _commit_and_get_stats(manager, _context_batch(request))
    _assert_iteration_delta(second_chunk_stats)
    assert request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=1, alloc_new=1, missed=1),
        _metric_call(alloc_total=1, alloc_new=1, missed=1),
    ]


def test_chunked_context_reports_generation_alloc_only_in_generation(resource_guard) -> None:
    request = _StatsRequest(1, list(range(8)), context_remaining_length=8)
    manager = resource_guard(_create_manager(gpu_bytes=8 << 20), request)

    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=4)
    request.context_current_position = 4
    request.context_remaining_length = 4
    manager.update_context_resources(_context_batch(request))
    first_chunk_stats = _commit_and_get_stats(manager, _context_batch(request))
    assert first_chunk_stats.iter_gen_alloc_blocks == 0
    assert request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=1, alloc_new=1, missed=1),
    ]

    request.is_first_context_chunk = False
    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=4)
    _finish_context(manager, request)
    second_chunk_stats = _commit_and_get_stats(manager, _context_batch(request))
    assert second_chunk_stats.iter_gen_alloc_blocks == 0
    assert request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=1, alloc_new=1, missed=1),
        _metric_call(alloc_total=1, alloc_new=1, missed=1),
    ]

    assert manager.try_allocate_generation(request)
    generation_stats = _commit_and_get_stats(manager, _generation_batch(request))
    _assert_iteration_delta(generation_stats, alloc_total=1, alloc_new=1, gen_alloc=1)
    assert request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=1, alloc_new=1, missed=1),
        _metric_call(alloc_total=1, alloc_new=1, missed=1),
        _metric_call(alloc_total=1, alloc_new=1),
    ]


def test_all_reusable_policy_commits_each_context_chunk(resource_guard) -> None:
    request = _StatsRequest(1, list(range(8)), context_remaining_length=8)
    manager = resource_guard(
        _create_manager(gpu_bytes=8 << 20, block_reuse_policy="all_reusable"), request
    )
    assert not manager.kv_cache_manager_py_config.commit_min_snapshot

    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=4)
    request.context_current_position = 4
    request.context_remaining_length = 4
    manager.update_context_resources(_context_batch(request))

    kv_cache = manager.kv_cache_map[request.py_request_id]
    assert kv_cache.num_committed_tokens == 4
    assert kv_cache.history_length == 4


def test_per_request_policy_delays_commit_until_last_context_chunk(resource_guard) -> None:
    request = _StatsRequest(1, list(range(8)), context_remaining_length=8)
    manager = resource_guard(
        _create_manager(
            gpu_bytes=8 << 20,
            block_reuse_policy="per_request",
        ),
        request,
    )
    assert manager.kv_cache_manager_py_config.commit_min_snapshot

    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=4)
    request.context_current_position = 4
    request.context_remaining_length = 4
    manager.update_context_resources(_context_batch(request))

    kv_cache = manager.kv_cache_map[request.py_request_id]
    assert kv_cache.num_committed_tokens == 0
    assert kv_cache.history_length == 4

    request.is_first_context_chunk = False
    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=4)
    request.context_current_position = 8
    request.context_remaining_length = 0
    manager.update_context_resources(_context_batch(request))

    assert kv_cache.num_committed_tokens == 8
    assert kv_cache.history_length == 8


def test_per_request_policy_commits_partial_final_context_chunk(resource_guard) -> None:
    request = _StatsRequest(1, list(range(6)), context_remaining_length=6)
    manager = resource_guard(
        _create_manager(
            gpu_bytes=8 << 20,
            block_reuse_policy="per_request",
        ),
        request,
    )

    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=6)
    _finish_context(manager, request)

    kv_cache = manager.kv_cache_map[request.py_request_id]
    assert kv_cache.num_committed_tokens == request.prompt_len
    assert kv_cache.history_length == request.prompt_len


@pytest.mark.parametrize(
    ("enable_partial_reuse", "expected_reused_tokens"), [(False, 8), (True, 9)]
)
def test_v2_propagates_partial_reuse_config(
    resource_guard, enable_partial_reuse: bool, expected_reused_tokens: int
) -> None:
    warmup_request = _StatsRequest(1, list(range(12)), context_remaining_length=12)
    reuse_request = _StatsRequest(2, list(range(10)), context_remaining_length=10)
    manager = resource_guard(
        _create_manager(
            gpu_bytes=8 << 20,
            enable_partial_reuse=enable_partial_reuse,
        ),
        warmup_request,
        reuse_request,
    )
    assert manager.kv_cache_manager_py_config.enable_partial_reuse is enable_partial_reuse

    assert manager.prepare_context(warmup_request)
    assert manager.resize_context(warmup_request, num_tokens=12)
    _finish_context(manager, warmup_request)
    manager.free_resources(warmup_request)

    assert manager.prepare_context(reuse_request)
    assert reuse_request.prepopulated_prompt == (expected_reused_tokens, TOKENS_PER_BLOCK)


def test_v2_generation_alloc_updates_request_metrics_unlike_v1(resource_guard) -> None:
    v1_request = _create_llm_request(101, list(range(8)))
    v2_request = _create_llm_request(201, list(range(8)))
    v1_manager = resource_guard(_create_v1_manager(gpu_bytes=8 << 20), v1_request)
    v2_manager = resource_guard(_create_manager(gpu_bytes=8 << 20), v2_request)

    v1_context_stats = _run_v1_context(v1_manager, v1_request)
    v2_context_stats = _run_v2_context(v2_manager, v2_request)
    _assert_iteration_delta(v1_context_stats, alloc_total=2, alloc_new=2, missed=2)
    _assert_iteration_delta(v2_context_stats, alloc_total=2, alloc_new=2, missed=2)
    _assert_request_stats(v1_request, alloc_total=2, alloc_new=2, missed=2)
    _assert_request_stats(v2_request, alloc_total=2, alloc_new=2, missed=2)

    v1_generation_stats = _run_v1_generation(v1_manager, v1_request)
    v2_generation_stats = _run_v2_generation(v2_manager, v2_request)
    _assert_iteration_delta(v1_generation_stats, alloc_total=1, alloc_new=1, gen_alloc=1)
    _assert_iteration_delta(v2_generation_stats, alloc_total=1, alloc_new=1, gen_alloc=1)
    # V2 records generation allocation in request-level alloc_total/new.
    # Legacy V1 only reports it through iteration/global generation counters.
    _assert_request_stats(v2_request, alloc_total=3, alloc_new=3, missed=2)
    _assert_request_stats(v1_request, alloc_total=2, alloc_new=2, missed=2)


def test_v2_partial_prompt_reuse_classification_matches_v1(resource_guard) -> None:
    v1_warmup_request = _create_llm_request(101, list(range(12)))
    v2_warmup_request = _create_llm_request(201, list(range(12)))
    v1_reuse_request = _create_llm_request(102, list(range(10)))
    v2_reuse_request = _create_llm_request(202, list(range(10)))
    v1_manager = resource_guard(
        _create_v1_manager(gpu_bytes=8 << 20), v1_warmup_request, v1_reuse_request
    )
    v2_manager = resource_guard(
        _create_manager(gpu_bytes=8 << 20), v2_warmup_request, v2_reuse_request
    )

    _run_v1_context(v1_manager, v1_warmup_request)
    _run_v2_context(v2_manager, v2_warmup_request)
    v1_manager.free_resources(v1_warmup_request)
    v2_manager.free_resources(v2_warmup_request)

    v1_reuse_stats = _run_v1_context(v1_manager, v1_reuse_request)
    v2_reuse_stats = _run_v2_context(v2_manager, v2_reuse_request)
    _assert_iteration_delta(v1_reuse_stats, reused=3, full_reused=2, partial_reused=1)
    _assert_iteration_delta(
        v2_reuse_stats,
        alloc_total=1,
        alloc_new=1,
        reused=3,
        full_reused=2,
        partial_reused=1,
        intra_copy=1,
        intra_copy_bytes=BYTES_PER_BLOCK,
    )
    _assert_request_stats(v1_reuse_request, reused=3)
    # V2 copies the partially reused block into a private slot before writing to it.
    _assert_request_stats(v2_reuse_request, alloc_total=1, alloc_new=1, reused=3)


def test_block_reuse_disabled_records_generation_alloc(resource_guard) -> None:
    request = _StatsRequest(1, list(range(8)), context_remaining_length=8)
    manager = resource_guard(_create_manager(gpu_bytes=8 << 20, enable_block_reuse=False), request)

    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=8)
    _finish_context(manager, request)

    stats = _commit_and_get_stats(manager, _context_batch(request))
    _assert_iteration_delta(stats, alloc_total=2, alloc_new=2, missed=2)
    assert request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=2, alloc_new=2, missed=2),
    ]

    assert manager.try_allocate_generation(request)
    generation_stats = _commit_and_get_stats(manager, _generation_batch(request))
    _assert_iteration_delta(generation_stats, alloc_total=1, alloc_new=1, gen_alloc=1)
    assert request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=2, alloc_new=2, missed=2),
        _metric_call(alloc_total=1, alloc_new=1),
    ]


def test_v2_partial_leaf_reuse_counts_reuse_with_private_copy(resource_guard) -> None:
    warmup_request = _StatsRequest(201, list(range(9)), context_remaining_length=9)
    reuse_request = _StatsRequest(202, list(range(10)), context_remaining_length=10)
    manager = resource_guard(
        _create_manager(gpu_bytes=8 << 20),
        warmup_request,
        reuse_request,
    )

    assert manager.prepare_context(warmup_request)
    assert manager.resize_context(warmup_request, num_tokens=9)
    _finish_context(manager, warmup_request)
    _commit_and_get_stats(manager, _context_batch(warmup_request))
    manager.free_resources(warmup_request)

    assert manager.prepare_context(reuse_request)
    assert reuse_request.prepopulated_prompt == (9, TOKENS_PER_BLOCK)
    assert manager.resize_context(reuse_request, num_tokens=1)
    _finish_context(manager, reuse_request)

    reuse_stats = _commit_and_get_stats(manager, _context_batch(reuse_request))
    _assert_iteration_delta(
        reuse_stats,
        alloc_total=1,
        alloc_new=1,
        reused=3,
        full_reused=2,
        partial_reused=1,
        intra_copy=1,
        intra_copy_bytes=BYTES_PER_BLOCK,
    )
    assert reuse_request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=1, alloc_new=1, reused=3),
    ]


def test_swa_context_reuse_stats_skip_stale_prefix_blocks(resource_guard) -> None:
    warmup_request = _StatsRequest(1, list(range(16)), context_remaining_length=16)
    reuse_request = _StatsRequest(2, list(range(16)), context_remaining_length=16)
    manager = resource_guard(
        _create_manager(
            gpu_bytes=8 << 20,
            num_layers=1,
            max_attention_window=[8],
        ),
        warmup_request,
        reuse_request,
    )

    assert manager.prepare_context(warmup_request)
    assert manager.resize_context(warmup_request, num_tokens=16)
    _finish_context(manager, warmup_request)
    manager.commit_scheduled_kv_cache_stats(_context_batch(warmup_request))
    assert manager.get_iteration_stats() is not None
    manager.free_resources(warmup_request)

    assert manager.prepare_context(reuse_request)
    assert reuse_request.prepopulated_prompt == (15, TOKENS_PER_BLOCK)
    assert manager.resize_context(reuse_request, num_tokens=1)
    _finish_context(manager, reuse_request)
    manager.commit_scheduled_kv_cache_stats(_context_batch(reuse_request))

    stats_report = manager.get_iteration_stats()
    assert stats_report is not None
    swa_stats = stats_report.by_window_size[8]
    _assert_iteration_delta(
        swa_stats,
        alloc_total=1,
        alloc_new=1,
        reused=2,
        full_reused=1,
        partial_reused=1,
        intra_copy=1,
        intra_copy_bytes=BYTES_PER_BLOCK,
    )
    assert reuse_request.kv_cache_perf_metric_calls == [
        _metric_call(alloc_total=1, alloc_new=1, reused=2),
    ]


def test_pool_group_stats_are_reported(resource_guard) -> None:
    request = _StatsRequest(1, list(range(8)), context_remaining_length=8)
    manager = resource_guard(
        _create_manager(
            gpu_bytes=16 << 20,
            num_layers=2,
            max_attention_window=[16, 8],
        ),
        request,
    )

    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=8)
    _finish_context(manager, request)
    manager.commit_scheduled_kv_cache_stats(_context_batch(request))

    stats_report = manager.get_iteration_stats()
    assert stats_report is not None
    assert set(stats_report.by_window_size) == {manager.max_seq_len, 8}
    assert set(stats_report.by_pool_group) == {0}

    pool_group = stats_report.by_pool_group[0]
    assert pool_group.pool_group_id == 0
    assert set(pool_group.window_sizes) == {manager.max_seq_len, 8}
    _assert_iteration_delta(pool_group.stats, alloc_total=4, alloc_new=4)

    life_cycle_stats = {
        stats.window_size: stats.stats for stats in stats_report.by_life_cycle.values()
    }
    assert set(life_cycle_stats) == {manager.max_seq_len, 8}
    _assert_iteration_delta(life_cycle_stats[manager.max_seq_len], missed=2)
    _assert_iteration_delta(life_cycle_stats[8], missed=2)

    _assert_iteration_delta(
        stats_report.by_window_size[manager.max_seq_len],
        alloc_total=2,
        alloc_new=2,
        missed=2,
    )
    _assert_iteration_delta(
        stats_report.by_window_size[8],
        alloc_total=2,
        alloc_new=2,
        missed=2,
    )


def _make_active_request(resource_guard) -> tuple[KVCacheManagerV2, _StatsRequest]:
    """Create a manager + request driven to an active generation state.

    The intermediate _commit_and_get_stats calls drain the iteration stats, so the
    suspend/resume counters are back to 0 when the helper returns regardless of
    what the admission path did.
    """
    request = _StatsRequest(1, list(range(8)), context_remaining_length=8)
    manager = resource_guard(_create_manager(gpu_bytes=8 << 20), request)

    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=8)
    _finish_context(manager, request)
    _commit_and_get_stats(manager, _context_batch(request))
    assert manager.try_allocate_generation(request)
    _commit_and_get_stats(manager, _generation_batch(request))
    return manager, request


def test_admission_is_not_counted_as_a_resume(resource_guard) -> None:
    """Bringing a brand-new request up must not increment the resume counter.

    A freshly-created _KVCache starts SUSPENDED and is activated by the resume()
    that prepare_context performs, so an ungated counter would tick once per
    admitted request -- turning iterResumedRequests into an arrival-rate metric
    and making the integration test's `resumed > 0` gate pass without any
    preemption ever happening.
    """
    request = _StatsRequest(1, list(range(8)), context_remaining_length=8)
    manager = resource_guard(_create_manager(gpu_bytes=8 << 20), request)

    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=8)
    _finish_context(manager, request)

    stats_report = manager.get_iteration_stats()
    assert stats_report is not None
    assert stats_report.suspended_requests == 0
    assert stats_report.resumed_requests == 0


def test_suspend_resume_iteration_stats_are_reported(resource_guard) -> None:
    """A suspend + successful resume increments the manager-level iteration counters.

    This is the black-box signal I-10 asserts on: offload/onboard bytes stay 0 on
    suspend (pages go LOCKED->HELD, kept on GPU), so they cannot confirm the
    ACTIVE<->SUSPENDED state machine fired -- these counters can.

    Unlike the admission path (see test_admission_is_not_counted_as_a_resume), this
    cache was already ACTIVE before being suspended, so the resume is a genuine
    preemption recovery and does count.
    """
    manager, request = _make_active_request(resource_guard)

    kv_cache = manager.kv_cache_map[request.py_request_id]
    assert kv_cache.is_active
    kv_cache.suspend()
    assert not kv_cache.is_active
    assert kv_cache.resume(manager._stream.cuda_stream)
    assert kv_cache.is_active

    stats_report = manager.get_iteration_stats()
    assert stats_report is not None
    assert stats_report.suspended_requests == 1
    assert stats_report.resumed_requests == 1


def _bring_up(manager: KVCacheManagerV2, request: _StatsRequest) -> None:
    """Drive *request* all the way to an ACTIVE generation state."""
    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=len(request.tokens))
    _finish_context(manager, request)
    _commit_and_get_stats(manager, _context_batch(request))
    assert manager.try_allocate_generation(request)
    _commit_and_get_stats(manager, _generation_batch(request))


def test_refused_resume_is_not_counted_as_a_recovery(resource_guard) -> None:
    """A resume() that is refused must not increment the resume counter.

    resume() returns False before it reaches ACTIVE when the hot tier sits above
    max_util_for_resume. The suspend that preceded it still counts -- the request
    really did leave the ACTIVE set -- but nothing was recovered, so
    resumed_requests must stay 0 and the cache must stay SUSPENDED.

    Without this case, a regression that counted resume *attempts* rather than
    successes (for example, hoisting the increment above the early returns in
    _KVCache.resume) would pass every other test in this file.

    Sizing is two-sided and easy to get wrong, so the numbers below are measured,
    not estimated (16 MiB => 8 blocks of 4 tokens):

      * A alone ACTIVE            -> 2/8 = 0.250 utilization
      * A + B both ACTIVE         -> 7/8 = 0.875
      * A SUSPENDED, B ACTIVE     -> 5/8 = 0.625

    Admission also goes through resume() -- a fresh cache starts SUSPENDED -- so
    the gate must be >= 0.250 or B could never be admitted in the first place.
    Refusal needs utilization strictly above the gate (the check is `>`, not
    `>=`), so the gate must be < 0.625. 0.4 sits at least 0.15 clear of both
    bounds. B must stay ACTIVE to hold the tier up: suspending A returns its
    pages to the pool, so a lone suspended request can never gate its own resume.
    """
    request_a = _StatsRequest(1, list(range(4)), context_remaining_length=4)
    request_b = _StatsRequest(2, list(range(100, 116)), context_remaining_length=16)
    manager = resource_guard(
        _create_manager(gpu_bytes=16 << 20, max_util_for_resume=0.4),
        request_a,
        request_b,
    )

    _bring_up(manager, request_a)
    _bring_up(manager, request_b)

    kv_cache_a = manager.kv_cache_map[request_a.py_request_id]
    assert kv_cache_a.is_active
    # Drain first: the _commit_and_get_stats calls above consume iteration stats,
    # so the counters must start from zero *after* the last bring-up.
    manager.get_iteration_stats()

    kv_cache_a.suspend()
    assert not kv_cache_a.is_active

    refused = not kv_cache_a.resume(manager._stream.cuda_stream)
    assert refused, (
        "resume() succeeded, so this test is not exercising the refusal path -- "
        "retune gpu_bytes/max_util_for_resume against the utilizations in the "
        "docstring so B alone sits strictly above the gate"
    )
    assert not kv_cache_a.is_active

    stats_report = manager.get_iteration_stats()
    assert stats_report is not None
    assert stats_report.suspended_requests == 1
    assert stats_report.resumed_requests == 0


def _decode_step_v2(manager: KVCacheManagerV2, request: LlmRequest, token: int) -> None:
    """One executor step: allocate, then the sampled token, then the post-forward update."""
    assert manager.try_allocate_generation(request)
    request.add_new_token(token, 0)
    manager.update_resources(_generation_batch(request))


def _decode_into_partial_block(manager: KVCacheManagerV2, request: LlmRequest) -> None:
    """Decode a 5-token prompt to 7 tokens of KV, all of the tail in its second block."""
    _run_v2_context(manager, request)
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    request.add_new_token(5, 0)
    for token in (6, 7):
        _decode_step_v2(manager, request, token)
    kv_cache = manager.kv_cache_map[request.py_request_id]
    # Neither step filled the block, so native has only the prompt; the rest is deferred.
    assert kv_cache.num_committed_tokens == 5
    assert manager.get_num_committed_tokens(request.py_request_id) == 7


def test_free_mid_generation_publishes_deferred_generation_tokens(resource_guard) -> None:
    request = _create_llm_request(1, list(range(5)), max_new_tokens=8)
    manager = resource_guard(_create_manager(gpu_bytes=16 << 20), request)
    _decode_into_partial_block(manager, request)

    manager.free_resources(request)

    # Token 7 has no KV, so a follower reuses positions 0-6; without the flush only the prompt's 5.
    follower = _StatsRequest(2, list(range(8)) + [100], context_remaining_length=9)
    resource_guard(manager, follower)
    assert manager.prepare_context(follower)
    assert follower.prepopulated_prompt_len == 7


def test_block_fill_publishes_deferred_generation_tokens_while_decoding(resource_guard) -> None:
    request = _create_llm_request(1, list(range(5)), max_new_tokens=8)
    manager = resource_guard(_create_manager(gpu_bytes=16 << 20), request)
    _decode_into_partial_block(manager, request)

    # This step's KV fills the second block, so it commits the deferred tokens with it.
    _decode_step_v2(manager, request, 8)
    kv_cache = manager.kv_cache_map[request.py_request_id]
    assert kv_cache.is_active
    assert kv_cache.num_committed_tokens == 8

    # The producer is still decoding; a follower reuses both full blocks, not just the first.
    follower = _StatsRequest(2, list(range(8)) + [100], context_remaining_length=9)
    resource_guard(manager, follower)
    assert manager.prepare_context(follower)
    assert follower.prepopulated_prompt_len == 8


def test_suspend_mid_generation_commits_deferred_generation_tokens(resource_guard) -> None:
    request = _create_llm_request(1, list(range(5)), max_new_tokens=8)
    manager = resource_guard(_create_manager(gpu_bytes=16 << 20), request)
    _decode_into_partial_block(manager, request)
    kv_cache = manager.kv_cache_map[request.py_request_id]

    manager.suspend_request(request)

    assert not kv_cache.is_active
    assert kv_cache.num_committed_tokens == 7
    assert manager.get_num_committed_tokens(request.py_request_id) == 7
