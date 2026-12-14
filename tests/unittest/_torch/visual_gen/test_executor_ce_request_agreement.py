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

"""CPU simulation of the CE request-completion handoff across two ranks."""

import queue
import threading
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.visual_gen import executor as executor_module
from tensorrt_llm._torch.visual_gen.parallel.ce_transport import CeTransportUnrecoverableError

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("fail_after_gather", [False, True])
def test_ce_request_waits_for_peer_postprocessing_before_publishing(
    monkeypatch: pytest.MonkeyPatch, fail_after_gather: bool
) -> None:
    """Rank 0 cannot publish an IPC handle while rank 1 may still fail."""
    rank_one_may_finish = threading.Event()
    rank_zero_waiting = threading.Event()
    handoff_done = threading.Event()
    barrier = threading.Barrier(2)
    status_lock = threading.Lock()
    statuses: dict[int, int] = {}
    status_group = object()
    group_creations = []
    set_timeouts = []

    def new_group(**kwargs):
        group_creations.append(kwargs)
        return status_group

    def all_reduce(status: torch.Tensor, *, group: object) -> None:
        assert group is status_group
        if threading.current_thread().name == "rank0":
            rank_zero_waiting.set()
        with status_lock:
            statuses[threading.get_ident()] = int(status.item())
        barrier.wait(timeout=10)
        status.fill_(sum(statuses.values()))
        barrier.wait(timeout=10)

    monkeypatch.setattr(executor_module.dist, "new_group", new_group)
    monkeypatch.setattr(executor_module.dist, "all_reduce", all_reduce)
    monkeypatch.setattr(
        executor_module.dist,
        "set_timeout",
        lambda timeout, group: set_timeouts.append((timeout, group)),
        raising=False,
    )
    monkeypatch.setattr(executor_module, "_cuda_memory_logging_enabled", lambda: False)

    def make_executor(rank: int):
        executor = object.__new__(executor_module.DiffusionExecutor)
        executor.rank = rank
        executor.world_size = 2
        executor.device_id = rank
        executor.in_client_process = False
        executor._request_status_group = None
        executor.response_queue = queue.Queue()
        executor.memory_monitor = SimpleNamespace(report_error=lambda _: None)
        pipeline = SimpleNamespace(
            _ulysses_ce_context=object(),
            ulysses_ce_use_count=0,
            default_generation_params={},
            extra_param_specs={},
            prepare_request=lambda _: None,
            request_warmup_cache_key=lambda _: (None,),
            _warmed_up_shapes=set(),
            classify_request_failure=lambda _: "server",
        )

        def run_inference(_):
            if rank == 1:
                assert rank_one_may_finish.wait(timeout=10)
            pipeline.ulysses_ce_use_count += 1
            if rank == 1 and fail_after_gather:
                raise RuntimeError("post-gather VAE processing failed")

            def to_handle(*, local: bool) -> None:
                assert not local
                handoff_done.set()

            return SimpleNamespace(to_handle=to_handle)

        pipeline.run_inference = run_inference
        executor.pipeline = pipeline
        return executor

    executors = [make_executor(0), make_executor(1)]
    errors: dict[int, Exception] = {}

    def run(rank: int) -> None:
        request = SimpleNamespace(
            request_id=7, batch_info=None, params=SimpleNamespace(extra_params=None)
        )
        try:
            executors[rank].process_request(request)
        except Exception as e:
            errors[rank] = e

    threads = [
        threading.Thread(target=run, args=(rank,), name=f"rank{rank}", daemon=True)
        for rank in (0, 1)
    ]
    for thread in threads:
        thread.start()
    assert rank_zero_waiting.wait(timeout=10)
    assert handoff_done.is_set()
    assert executors[0].response_queue.empty()
    rank_one_may_finish.set()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()

    assert len(group_creations) == 2
    assert all(call["backend"] == "gloo" for call in group_creations)
    assert all(call["timeout"] == executor_module.default_pg_timeout for call in group_creations)
    response = executors[0].response_queue.get_nowait()
    assert executors[0].response_queue.empty()
    if fail_after_gather:
        assert set_timeouts == [
            (timedelta(seconds=executor_module.REQUEST_FAILURE_TIMEOUT), status_group),
            (executor_module.default_pg_timeout, status_group),
        ]
        assert all(isinstance(errors[rank], CeTransportUnrecoverableError) for rank in (0, 1))
        assert response.output is None
        assert "another rank" in response.error_msg
    else:
        assert set_timeouts == []
        assert errors == {}
        assert response.error_msg is None
        assert response.output is not None


def test_ce_request_group_creation_failure_is_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = object.__new__(executor_module.DiffusionExecutor)
    executor.rank = 0
    executor.world_size = 2
    executor.device_id = 0
    executor._request_status_group = None
    executor.response_queue = queue.Queue()
    executor.pipeline = SimpleNamespace(
        _ulysses_ce_context=object(),
        ulysses_ce_use_count=0,
        classify_request_failure=lambda _: "server",
    )
    executor.memory_monitor = SimpleNamespace(
        report_error=lambda _: pytest.fail("worker continued")
    )
    monkeypatch.setattr(executor_module, "_cuda_memory_logging_enabled", lambda: False)

    def fail_group_creation(**_):
        raise RuntimeError("Gloo rendezvous failed")

    monkeypatch.setattr(executor_module.dist, "new_group", fail_group_creation)
    request = SimpleNamespace(request_id=7, batch_info=None)

    with pytest.raises(CeTransportUnrecoverableError, match="status group"):
        executor.process_request(request)

    response = executor.response_queue.get_nowait()
    assert response.request_id == 7
    assert response.output is None
    assert "status group" in response.error_msg
