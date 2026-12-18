# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A failed context send gives its pages back to a *real* KVCacheManagerV2.

``test_disagg_failed_send_release.py`` shows the coordinator terminates a request whose send failed
after it left the active list, against a fake page pool. This file shows what that termination is
worth: the pages of a real ``KVCacheManagerV2`` come back, the pool utilization returns to its
baseline, and a pool that could hold only a few prompts at once survives a long run of failed sends
-- the incident (a leak of prompt_len / tokens_per_block pages per failed send until
the V2 scheduler declared a deadlock).

These tests allocate device memory pools.
"""

import gc

import pytest
import torch
from coordinator_harness import CoordinatorHarness as _Harness
from coordinator_harness import TransferRequest
from fake_executor_effects import FakeExecutorEffects

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="allocates real KV cache pools"
)

DataType = tensorrt_llm.bindings.DataType
CacheType = tensorrt_llm.bindings.internal.batch_manager.CacheType
TOKENS_PER_BLOCK = 32
PROMPT_LEN = 512  # 16 pages per prompt; the pool below holds 64 pages (2048 tokens)


def _make_manager() -> KVCacheManagerV2:
    return KVCacheManagerV2(
        kv_cache_config=KvCacheConfig(max_tokens=2048, enable_block_reuse=True),
        kv_cache_type=CacheType.SELF,
        num_layers=2,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=1024,
        max_batch_size=4,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=DataType.HALF,
        vocab_size=32000,
        kv_connector_manager=None,
    )


def _prefill(manager: KVCacheManagerV2, request_id: int) -> LlmRequest:
    """One whole-prompt context pass: the request holds its pages afterwards."""
    request = LlmRequest(
        request_id=request_id,
        max_new_tokens=4,
        input_tokens=[(request_id * 7 + i) % 30000 for i in range(PROMPT_LEN)],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    assert manager.prepare_context(request)
    assert manager.resize_context(request, request.context_remaining_length)
    batch = ScheduledRequests()
    batch.append_context_request(request)
    manager.prepare_resources(batch)
    return request


def _unavailable_blocks(manager: KVCacheManagerV2) -> int:
    stats = manager.get_kv_cache_stats()
    return int(stats.max_num_blocks - stats.free_num_blocks)


class _ManagerEffects(FakeExecutorEffects):
    """Terminating a request frees its resources on the real manager, as the executor does.

    The coordinator is handed request stubs; ``real`` maps their ids to the requests the manager
    knows, which is what the executor's own ``terminate_request`` would hold.
    """

    def __init__(self, manager: KVCacheManagerV2) -> None:
        super().__init__()
        self.manager = manager
        self.real: dict[int, LlmRequest] = {}

    def terminate_request(self, request) -> None:
        super().terminate_request(request)
        self.manager.free_resources(self.real[request.py_request_id])


@pytest.fixture
def manager():
    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    mgr = _make_manager()
    yield mgr
    mgr.shutdown()
    del mgr
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(autouse=True)
def _release_departed_failed_send(monkeypatch):
    """The switch the GB300 context servers set (deployment defaults); off by default."""
    monkeypatch.setenv(coordinator_module.RELEASE_DEPARTED_FAILED_SEND_ENV, "1")


def _coordinator_over(manager: KVCacheManagerV2) -> _Harness:
    """The harness coordinator with the executor effects bound to the real manager.

    The request stubs the coordinator sees share ids with the real requests; the transfer manager
    only counts claims by id, and ``terminate_request`` hands the real request to the manager.
    """
    h = _Harness()
    h.effects = _ManagerEffects(manager)
    h.coordinator._effects = h.effects
    return h


def _send_and_fail(h: _Harness, real: LlmRequest) -> None:
    stub = TransferRequest(real.py_request_id, prompt_len=PROMPT_LEN)
    h.effects.real[stub.py_request_id] = real
    h.send(stub)  # off the active list: the transfer manager owns it alone
    h.transceiver.finish_send(stub, outcome="error")
    h.coordinator.reap_context_sends(0)


def test_pages_of_a_failed_send_return_to_the_pool(manager) -> None:
    baseline = _unavailable_blocks(manager)
    real = _prefill(manager, 1)
    held = _unavailable_blocks(manager)
    assert held > baseline, "the prefill must hold pages for the test to mean anything"
    h = _coordinator_over(manager)

    _send_and_fail(h, real)

    assert len(h.effects.terminated) == 1
    assert _unavailable_blocks(manager) == baseline, "the failed send left its pages pinned"


def test_a_long_run_of_failed_sends_never_starves_the_pool(manager) -> None:
    """Twenty prompts of 16 pages on a 64-page pool: without the release the fifth would be refused."""
    h = _coordinator_over(manager)
    baseline = _unavailable_blocks(manager)

    for request_id in range(1, 21):
        real = _prefill(manager, request_id)  # asserts the pages were available
        _send_and_fail(h, real)
        assert _unavailable_blocks(manager) == baseline, f"request {request_id} leaked pages"
