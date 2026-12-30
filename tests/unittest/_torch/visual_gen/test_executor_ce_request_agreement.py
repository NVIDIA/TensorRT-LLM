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

"""CPU checks of the CE and CFG request-completion handoff across two ranks."""

import queue
import threading
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm._torch.visual_gen import executor as executor_module
from tensorrt_llm._torch.visual_gen.output import PipelineOutput
from tensorrt_llm._torch.visual_gen.parallel.ce_transport import CeTransportUnrecoverableError
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline, CfgParallelError
from tensorrt_llm._torch.visual_gen.utils import classify_worker_error

pytestmark = pytest.mark.cpu_only


def test_discarded_local_output_releases_its_handle() -> None:
    output = PipelineOutput(image=torch.ones(1))
    output.to_handle(local=True)
    handle = vars(output)["image"]
    assert isinstance(handle, dict)

    output.release_handles()

    assert output.image is None
    with pytest.raises(RuntimeError, match="missing from same-process registry"):
        SharedTensorContainer.from_dict(handle).get_local_view()


def _run_cfg_step(rank: int) -> None:
    mapping = SimpleNamespace(cfg_size=2, cfg_group=dist.group.WORLD)
    pipeline = SimpleNamespace(pipeline_config=SimpleNamespace(visual_gen_mapping=mapping))

    def forward(*_: object) -> torch.Tensor:
        if rank == 1:
            raise torch.OutOfMemoryError("CFG branch ran out of memory")
        return torch.zeros(1)

    BasePipeline._denoise_step_cfg_parallel(
        pipeline, None, None, 0, None, None, forward, 2.0, 0.0, 1, {}
    )


@pytest.mark.parametrize(
    "failure_stage", ["none", "before_ce", "before_ce_fatal", "after_ce", "cfg"]
)
def test_request_waits_for_peer_completion_before_publishing(
    monkeypatch: pytest.MonkeyPatch, failure_stage: str
) -> None:
    """Rank 0 cannot publish an IPC handle while rank 1 may still fail."""
    rank_one_may_finish = threading.Event()
    rank_zero_waiting = threading.Event()
    handoff_done = threading.Event()
    handoff_released = threading.Event()
    cfg = failure_stage == "cfg"
    barrier = threading.Barrier(2)
    status_lock = threading.Lock()
    statuses: dict[str, torch.Tensor] = {}
    status_group = object()
    group_creations = []
    set_timeouts = []

    def new_group(**kwargs: object) -> object:
        group_creations.append(kwargs)
        return status_group

    def all_reduce(status: torch.Tensor, *, op: object, group: object) -> None:
        assert group is status_group
        assert op == dist.ReduceOp.MAX
        assert status.shape == (3,)
        if threading.current_thread().name == "rank0":
            rank_zero_waiting.set()
        with status_lock:
            statuses[threading.current_thread().name] = status.clone()
        barrier.wait(timeout=10)
        status.copy_(torch.stack(list(statuses.values())).amax(dim=0))
        barrier.wait(timeout=10)

    def broadcast(payload, *, src, group):
        assert cfg and group is status_group and src == 1
        if threading.current_thread().name == "rank1":
            assert payload == [("CFG branch ran out of memory", "capacity")]
        else:
            payload[0] = ("CFG branch ran out of memory", "capacity")

    monkeypatch.setattr(executor_module.dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(executor_module.dist, "new_group", new_group)
    monkeypatch.setattr(executor_module.dist, "all_reduce", all_reduce)
    monkeypatch.setattr(
        executor_module.dist,
        "set_timeout",
        lambda timeout, group: set_timeouts.append((timeout, group)),
        raising=False,
    )
    monkeypatch.setattr(executor_module, "_cuda_memory_logging_enabled", lambda: False)

    def make_executor(rank: int) -> executor_module.DiffusionExecutor:
        executor = object.__new__(executor_module.DiffusionExecutor)
        executor.rank = rank
        executor.world_size = 2
        executor.device_id = rank
        executor.in_client_process = False
        executor._request_status_group = None
        executor.response_queue = queue.Queue()
        executor.memory_monitor = SimpleNamespace(report_error=lambda _: None)
        executor.visual_gen_args = SimpleNamespace(
            parallel_config=SimpleNamespace(cfg_size=2 if cfg else 1)
        )
        pipeline = SimpleNamespace(
            _ulysses_ce_context=SimpleNamespace(has_live_transport=not cfg),
            ulysses_ce_use_count=0,
            default_generation_params={},
            extra_param_specs={},
            prepare_request=lambda _: None,
            request_warmup_cache_key=lambda _: (None,),
            _warmed_up_shapes=set(),
            classify_request_failure=classify_worker_error if cfg else lambda _: "server",
        )

        def run_inference(_: object) -> SimpleNamespace:
            if rank == 1:
                assert rank_one_may_finish.wait(timeout=10)
            if rank == 1 and cfg:
                # The peer has returned to the host, but its gather may still be pending.
                _run_cfg_step(rank)
            if failure_stage in ("none", "after_ce"):
                pipeline.ulysses_ce_use_count += 1
            if rank == 1 and failure_stage != "none":
                if failure_stage == "before_ce_fatal":
                    raise CeTransportUnrecoverableError("peer transport failed")
                raise RuntimeError("peer inference failed")

            def to_handle(*, local: bool) -> None:
                assert not local
                handoff_done.set()

            return SimpleNamespace(to_handle=to_handle, release_handles=handoff_released.set)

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
    ready_to_release = False
    try:
        assert rank_zero_waiting.wait(timeout=10)
        assert handoff_done.is_set()
        assert executors[0].response_queue.empty()
        ready_to_release = True
    finally:
        rank_one_may_finish.set()
        if not ready_to_release:
            barrier.abort()
        for thread in threads:
            thread.join(timeout=10)
    assert all(not thread.is_alive() for thread in threads)

    assert len(group_creations) == 2
    assert all(call["backend"] == "gloo" for call in group_creations)
    assert all(call["timeout"] == executor_module.default_pg_timeout for call in group_creations)
    ce_used = int(failure_stage in ("none", "after_ce"))
    assert statuses["rank0"].tolist() == [0, ce_used, 0]
    retire = int(ce_used or failure_stage == "before_ce_fatal" or cfg)
    assert statuses["rank1"].tolist() == [int(failure_stage != "none"), retire, int(cfg)]
    response = executors[0].response_queue.get_nowait()
    assert executors[0].response_queue.empty()
    if failure_stage != "none":
        assert handoff_released.is_set()
        timeout = (timedelta(seconds=executor_module.REQUEST_FAILURE_TIMEOUT), status_group)
        reset = (executor_module.default_pg_timeout, status_group)
        assert set_timeouts.count(timeout) == set_timeouts.count(reset) == (2 if cfg else 1)
        assert response.output is None
        if cfg:
            assert response.error_type == "capacity"
            assert response.error_msg == "CFG branch ran out of memory"
            assert all(isinstance(errors[rank], CfgParallelError) for rank in (0, 1))
        elif failure_stage in ("after_ce", "before_ce_fatal"):
            assert "another rank" in response.error_msg
            assert all(isinstance(errors[rank], CeTransportUnrecoverableError) for rank in (0, 1))
        else:
            assert "another rank" in response.error_msg
            assert errors == {}
            assert response.error_type == "server"
    else:
        assert not handoff_released.is_set()
        assert set_timeouts == []
        assert errors == {}
        assert response.error_msg is None
        assert response.output is not None


def _run_gloo_request_recovery_rank(rank: int, rendezvous_file: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        executor = object.__new__(executor_module.DiffusionExecutor)
        executor.rank = rank
        executor.world_size = 2
        executor.device_id = rank
        executor.in_client_process = False
        executor._request_status_group = None
        executor.response_queue = queue.Queue()
        executor.memory_monitor = SimpleNamespace(report_error=lambda _: None)

        def run_inference(request: SimpleNamespace) -> SimpleNamespace:
            if rank == 1 and request.request_id == 1:
                raise RuntimeError("rank 1 failed before CE")
            return SimpleNamespace(
                to_handle=lambda *, local: None,
                release_handles=lambda: None,
            )

        executor.pipeline = SimpleNamespace(
            _ulysses_ce_context=SimpleNamespace(has_live_transport=True),
            ulysses_ce_use_count=0,
            default_generation_params={},
            extra_param_specs={},
            prepare_request=lambda _: None,
            request_warmup_cache_key=lambda _: (None,),
            _warmed_up_shapes=set(),
            classify_request_failure=lambda _: "server",
            run_inference=run_inference,
        )

        first_status_group = None
        for request_id in (1, 2):
            request = SimpleNamespace(
                request_id=request_id,
                batch_info=None,
                params=SimpleNamespace(extra_params=None),
            )
            executor.process_request(request)
            status_group = executor._request_status_group
            assert status_group is not None
            assert dist.get_backend(status_group) == "gloo"
            if request_id == 1:
                first_status_group = status_group
            else:
                assert status_group is first_status_group
            if rank == 0:
                response = executor.response_queue.get_nowait()
                assert response.request_id == request_id
                if request_id == 1:
                    assert response.output is None
                    assert "another rank" in response.error_msg
                else:
                    assert response.error_msg is None
                    assert response.output is not None
                assert executor.response_queue.empty()
            else:
                assert executor.response_queue.empty()

        # A CFG-only worker fails before the model collective. It must leave the
        # worker loop even though the peer cannot reach request completion.
        executor.pipeline._ulysses_ce_context = None
        executor.visual_gen_args = SimpleNamespace(parallel_config=SimpleNamespace(cfg_size=2))
        executor.pipeline.classify_request_failure = classify_worker_error

        # Both hosts finish. The failing branch can be local or remote to the client.
        for failed_rank in (0, 1):
            executor.pipeline.run_inference = (
                (lambda _: _run_cfg_step(1)) if rank == failed_rank else run_inference
            )
            with pytest.raises(CfgParallelError):
                executor.process_request(
                    SimpleNamespace(request_id=3, batch_info=None, params=SimpleNamespace())
                )
            if rank == 0:
                response = executor.response_queue.get_nowait()
                assert response.error_type == "capacity"
                assert response.error_msg == "CFG branch ran out of memory"

        executor.pipeline.run_inference = lambda _: _run_cfg_step(rank)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(executor_module, "REQUEST_FAILURE_TIMEOUT", 1.0)
            started = time.monotonic()
            with pytest.raises(CfgParallelError, match="agreement failed"):
                executor.process_request(
                    SimpleNamespace(request_id=3, batch_info=None, params=SimpleNamespace())
                )
            if rank == 1:
                assert time.monotonic() - started < 15  # Well before the model group's 30s timeout.
    finally:
        dist.destroy_process_group()


def test_gloo_recovers_before_ce_and_retires_on_stalled_cfg_peer(tmp_path: Path) -> None:
    context = mp.spawn(
        _run_gloo_request_recovery_rank,
        args=(str(tmp_path / "gloo-init"),),
        nprocs=2,
        join=False,
    )
    deadline = time.monotonic() + 90
    try:
        while not context.join(timeout=5):
            assert time.monotonic() < deadline, "Gloo request recovery did not finish"
    finally:
        for process in context.processes:
            if process.is_alive():
                process.kill()
                process.join()


def test_ce_request_skips_status_group_without_live_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = SimpleNamespace(
        world_size=2,
        pipeline=SimpleNamespace(
            _ulysses_ce_context=SimpleNamespace(has_live_transport=False),
            ulysses_ce_use_count=0,
        ),
    )
    monkeypatch.setattr(
        executor_module.dist,
        "new_group",
        lambda **_: pytest.fail("Gloo status group created without a live CE transport"),
    )

    with executor_module._request_completion_rendezvous(executor, 0):
        pass


def test_ce_request_group_creation_failure_is_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = object.__new__(executor_module.DiffusionExecutor)
    executor.rank = 0
    executor.world_size = 2
    executor.device_id = 0
    executor._request_status_group = None
    executor.response_queue = queue.Queue()
    executor.pipeline = SimpleNamespace(
        _ulysses_ce_context=SimpleNamespace(has_live_transport=True),
        ulysses_ce_use_count=0,
        classify_request_failure=lambda _: "server",
    )
    executor.memory_monitor = SimpleNamespace(
        report_error=lambda _: pytest.fail("worker continued")
    )
    monkeypatch.setattr(executor_module, "_cuda_memory_logging_enabled", lambda: False)

    def fail_group_creation(**_: object) -> NoReturn:
        raise RuntimeError("Gloo rendezvous failed")

    monkeypatch.setattr(executor_module.dist, "new_group", fail_group_creation)
    request = SimpleNamespace(request_id=7, batch_info=None)

    with pytest.raises(CeTransportUnrecoverableError, match="status group"):
        executor.process_request(request)

    response = executor.response_queue.get_nowait()
    assert response.request_id == 7
    assert response.output is None
    assert "status group" in response.error_msg
