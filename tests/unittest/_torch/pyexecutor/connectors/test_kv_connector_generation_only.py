# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The connector's generation-only guard, driven by a real ``LlmRequest``.

``KvCacheConnectorManager.get_num_new_matched_tokens`` is reached from two
directions. The C++ trampoline in ``cpp/tensorrt_llm/nanobind/batch_manager/
kvCacheConnector.cpp`` passes ``LlmRequest const&``, which nanobind casts by
copy, so that caller hands in a ``bindings.internal.batch_manager.LlmRequest``
-- the base class, where ``is_generation_only_request`` is a ``def_prop_ro``.
Python callers hold the ``_torch`` subclass. Both must read the flag the same
way.

Every other connector test stubs the request, and a stub satisfies whichever
spelling the guard happens to use. Only a real request pins the two together.
"""

from unittest.mock import MagicMock

import pytest
from _torch.pyexecutor.llm_request_factory import make_llm_request

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import KvCacheConnectorManager
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings import executor as trtllm
from tensorrt_llm.bindings.internal.batch_manager import LlmRequest as NativeLlmRequest

pytestmark = pytest.mark.cpu_only


def test_generation_only_guard_reads_the_request_type():
    """The guard must fire on the request type, not on attribute truthiness.

    Spelling ``is_generation_only_request`` as a method on the subclass makes
    ``request.is_generation_only_request`` a bound method, which is always
    truthy. The guard then rejects every request, context ones included, and
    nothing raises or logs at the attribute access itself.
    """
    worker = MagicMock()
    scheduler = MagicMock()
    scheduler.get_num_new_matched_tokens.return_value = (0, False)

    manager = KvCacheConnectorManager(worker, scheduler=scheduler)

    ctx_req = make_llm_request(1, trtllm.RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION)
    assert not ctx_req.is_generation_only_request
    assert manager.get_num_new_matched_tokens(ctx_req, 0) == 0
    assert scheduler.get_num_new_matched_tokens.call_count == 1

    gen_req = make_llm_request(2, trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY)
    assert gen_req.is_generation_only_request
    with pytest.raises(RuntimeError, match="generation-only"):
        manager.get_num_new_matched_tokens(gen_req, 0)

    # The connector was never consulted about the generation-only request.
    assert scheduler.get_num_new_matched_tokens.call_count == 1


def test_unkeyed_media_skips_connector_loads_and_saves():
    scheduler = MagicMock()
    manager = KvCacheConnectorManager(MagicMock(), scheduler=scheduler)
    private = LlmRequest(
        request_id=1,
        max_new_tokens=1,
        input_tokens=[1, 2, 3],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        py_multimodal_data={"image": {"pixel_values": [1]}},
    )
    keyed = make_llm_request(2, trtllm.RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION)
    cache = MagicMock()
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [keyed, private]
    manager.prefix_reservations_enabled = True
    scheduler.reserve_prefix.return_value = (32, False)
    scheduler.probe_num_matched_tokens.return_value = 32
    assert manager.probe_num_matched_tokens(private, 0) is None
    assert manager.probe_num_matched_tokens(keyed, 0) == 32
    assert manager.reserve_prefix(private, 0) is None
    assert manager.get_num_new_matched_tokens(NativeLlmRequest(private), 0) == 0
    manager.update_state_after_alloc(private, [3])
    manager.build_scheduler_output(batch, cache)
    assert manager._scheduler_output is not None
    assert [req.request_id for req in manager._scheduler_output.new_requests] == [2]
    batch.context_requests_last_chunk = []
    batch.generation_requests = [private]
    manager.build_scheduler_output(batch, cache)
    assert manager._scheduler_output is not None
    assert not manager._scheduler_output.cached_requests
    assert not manager.request_finished(private, [3])
    scheduler.probe_num_matched_tokens.assert_called_once_with(keyed, 0)
    scheduler.reserve_prefix.assert_not_called()
    scheduler.get_num_new_matched_tokens.assert_not_called()
    scheduler.update_state_after_alloc.assert_not_called()
    scheduler.request_finished.assert_not_called()
