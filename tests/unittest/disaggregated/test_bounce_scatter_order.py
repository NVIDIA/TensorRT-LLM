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
"""CPU-only tests for ordering the transfer-agent bounce receive scatter on the forward stream."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.disaggregation.native import transfer
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm._torch.pyexecutor import py_executor

pytestmark = pytest.mark.cpu_only


class _FakeAgent:
    name = "fake-agent"

    def __init__(self, bounce_enabled=True):
        self.bounce_enabled = bounce_enabled
        self.calls = []

    def set_scatter_order_stream(self, handle):
        self.calls.append(handle)
        return True


@pytest.mark.parametrize(
    "bounce_enabled, buffer_mb, expected",
    [(True, 1024, True), (True, 0, False), (False, 1024, False)],
    ids=["bounce_active", "no_bounce_buffer", "bounce_init_failed"],
)
def test_the_scatter_is_ordered_only_with_an_active_agent_bounce(
    bounce_enabled, buffer_mb, expected
):
    agent = _FakeAgent(bounce_enabled)
    worker = transfer.TransferWorker.__new__(transfer.TransferWorker)
    worker._agent = agent
    worker._config = SimpleNamespace(agent_buffer_size_mb=buffer_mb)
    assert worker.set_scatter_order_stream(0xABC0) is expected
    assert agent.calls == ([0xABC0] if expected else [])


@pytest.mark.parametrize("handle", [None, 0, 0xABC0])
def test_wake_restores_configured_scatter_order_stream(handle: int | None) -> None:
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._shutdown_complete = True
    transceiver._initial_instance_name = "worker"
    transceiver._sleep_epoch = 0
    transceiver._scatter_order_stream = None
    worker = Mock()
    transceiver._transfer_worker = worker
    if handle is not None:
        transceiver.set_execution_stream(Mock(cuda_stream=handle))
        worker.set_scatter_order_stream.assert_called_once_with(handle)

    transceiver._transport_state = "parked"
    transceiver.rebuild_after_kv_map()
    replacement = worker.rebuild.return_value
    if handle is None:
        replacement.set_scatter_order_stream.assert_not_called()
    else:
        replacement.set_scatter_order_stream.assert_called_once_with(handle)


def test_the_executor_arms_the_execution_stream_only_after_warmup():
    class _Transceiver:
        def __init__(self):
            self.calls = []

        def set_execution_stream(self, stream):
            self.calls.append(stream)
            return True

    ex = py_executor.PyExecutor.__new__(py_executor.PyExecutor)
    ex.kv_cache_transceiver = _Transceiver()
    ex.execution_stream = SimpleNamespace(cuda_stream=0x5150)
    ex._is_warmup = True
    assert ex._arm_kv_transfer_order_stream() is False
    assert ex.kv_cache_transceiver.calls == []
    ex._is_warmup = False
    assert ex._arm_kv_transfer_order_stream() is True
    assert ex.kv_cache_transceiver.calls == [ex.execution_stream]
